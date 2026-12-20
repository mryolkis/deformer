// TICKS is the model's STFT frame count supplied at compilation.
// Native conversions let NVRTC compile without installed CUDA headers.
struct B {
    unsigned short bits;
    __device__ explicit B(float v) { asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(v)); }
    __device__ operator float() const { return __uint_as_float(unsigned(bits)<<16); }
    __device__ B operator+(B other) const {return B(float(*this)+float(other));}
    __device__ void operator+=(B other) {*this=*this+other;}
};
using U = unsigned;
#define KERNEL extern "C" __global__ void
#define FOR(i,n) for(U i=blockDim.x*blockIdx.x+threadIdx.x; i<(n); i+=gridDim.x*blockDim.x)
KERNEL to_float(const B* x,float* y,U n){FOR(i,n)y[i]=float(x[i]);}

// N overlapping bands are padded on the frequency axis before convolution.
KERNEL band_in(const B* x,B* y,U c,U f,U start,U n,U left,U width){
    FOR(i,c*width*TICKS){
        U j=i/TICKS%width-left;
        y[i]=j<n ? x[((i/(width*TICKS))*f+start+j)*TICKS+i%TICKS] : B(0.f);
    }
}
KERNEL band_out(const B* x,B* y,const B* bias,U c,U f){
    FOR(i,c*f*TICKS){
        U j=i/TICKS;
        y[i]=x[(j%c*f+j/c)*TICKS+i%TICKS]+bias[j%c];
    }
}
KERNEL bias_add(B* x,const B* bias,U n,U c,U inner){
    FOR(i,n) x[i]+=bias[(i/inner)%c];
}
KERNEL glu(const B* x,const B* bias,B* y,U n,U c){
    FOR(i,n){
        U j=i/(c*TICKS)*c*TICKS+i;
        U k=(i/TICKS)%c;
        float v=float(x[j+c*TICKS]+bias[k+c]);
        y[i]=B(float(x[j]+bias[k])*(1.f/(1.f+expf(-v))));
    }
}
KERNEL depthwise(const B* x,const B* w,const B* bias,B* y,U n,U c){
    FOR(i,n){
        U k=(i/TICKS)%c;
        float s=float(bias[k]);
        if(i%TICKS) s+=float(x[i-1])*float(w[3*k]);
        s+=float(x[i])*float(w[3*k+1]);
        if(i%TICKS+1<TICKS) s+=float(x[i+1])*float(w[3*k+2]);
        y[i]=B(s);
    }
}
KERNEL skip_add(B* x,const B* value,const B* bias,U n,U c){
    FOR(i,n)x[i]+=value[i]+bias[i/TICKS%c];
}
__device__ float gelu(float x){return 0.5f*x*(1.f+erff(x*0.7071067811865475244f));}
KERNEL insert_band(const B* x,B* y,U c,U f,U n,U offset){
    FOR(i,n*c*TICKS){
        U r=i/TICKS;
        y[((r%c)*f+offset+r/c)*TICKS+i%TICKS]=B(gelu(float(x[i])));
    }
}

// Parallel Welford moments, first per thread, then across the 32 lanes.
struct Moments {
    float mean,m2,n;
    __device__ void add(float x){
        float delta=x-mean;
        n+=1.f;
        mean+=delta/n;
        m2=fmaf(delta,x-mean,m2);
    }
    __device__ void merge(Moments b){
        if(!b.n)return;
        if(!n){*this=b;return;}
        float delta=b.mean-mean, ratio=b.n/(n+b.n);
        mean=fmaf(delta,ratio,mean);
        m2=fmaf(delta*delta*n,ratio,m2+b.m2);
        n+=b.n;
    }
    __device__ void warp(){
        for(U d=16;d;d>>=1){
            Moments v={__shfl_down_sync(~0u,mean,d),__shfl_down_sync(~0u,m2,d),
                       __shfl_down_sync(~0u,n,d)};
            merge(v);
        }
    }
};

KERNEL group_norm(const B* x,const float* w,const float* bias,B* y,U c,U swish){
    __shared__ Moments groups[16];
    U lane=threadIdx.x, n=c*TICKS, offset=blockIdx.x*n;
    Moments s={};
    for(U i=lane;i<n;i+=blockDim.x)s.add(float(x[offset+i]));
    s.warp();
    if(lane%32==0)groups[lane/32]=s;
    __syncthreads();
    if(lane<32){
        s=lane<blockDim.x/32?groups[lane]:Moments{};
        s.warp();
        if(lane==0) groups[0]={s.mean,rsqrtf(s.m2/s.n+1.e-5f),0};
    }
    __syncthreads();
    for(U i=lane;i<n;i+=blockDim.x){
        U k=i/TICKS;
        float a=w[k]*groups[0].m2;
        float b=bias[k]-__fmul_rn(a,groups[0].mean);
        float v=fmaf(a,float(x[offset+i]),b);
        y[offset+i]=B(swish ? v*(1.f/(1.f+expf(-v))) : v);
    }
}
// The vectorized LayerNorm reduces groups of four channels per lane.
__device__ Moments combine_equal(Moments a,Moments b){
    float d=a.mean-b.mean;
    return {(a.mean+b.mean)*0.5f, fmaf(d*d*a.n,0.5f,a.m2+b.m2),2.f*a.n};
}
// At width 768 each of the first two warps has twice as many values
// as its partner. Match the FP32 multiply-add order of PyTorch's Welford merge.
__device__ Moments combine_256_128(Moments a,Moments b){
    float d=a.mean-b.mean;
    return {fmaf(b.mean,1.f/3,a.mean*(2.f/3)),fmaf(d*d*128.f,2.f/3,a.m2+b.m2),384.f};
}
// Both axes visit [window, frequency, time, slot / 2, channel]. Only
// transpose frequency and time inside each independent window.
__device__ U pair_row(U row,U freq,U pairs){
    U pair=row/(freq ? freq : TICKS)/2;
    U outer=pair/pairs;
    U token=freq ? (outer/TICKS*freq+row%freq)*TICKS+outer%TICKS : outer*TICKS+row%TICKS;
    return token*pairs+pair%pairs;
}
__device__ float add_residual(float x,B delta,U round){
    float v=x+float(delta);
    return round ? float(B(v)) : v;
}
// All widths are multiples of four, so each lane can load 16 bytes.
// Before the MLP, y holds the projection to add to x before normalization.
struct __align__(16) Four { float v[4]; };
KERNEL layer_norm(Four* even,Four* odd,const Four* w,const Four* bias,B* y,U base,U freq,U slots,U c,U add,U round){
    __shared__ Moments groups[8];
    U lane=threadIdx.x, i=lane*4;
    // Visit freshly projected blocks first while their data is still in L2.
    U block=add ? gridDim.x-1-blockIdx.x : blockIdx.x;
    U row=base+block;
    Four* x=(row/(freq ? freq : TICKS)%2 ? odd : even)+pair_row(row,freq,slots/2)*(c/4);
    y+=block*c;
    bool full=c==256 || c==512 || c==768 || c<=16;
    Moments s={};
    // PyTorch uses four warps. At width 768 the first 64 lanes also
    // consume channels 512..767 before reducing within the warp.
    Four vals[2];
    U count=(i<c)+(c==768 && lane<64);
    #pragma unroll
    for(int pass=0;pass<2;pass++)if(pass<count){
        U j=lane+pass*128;
        vals[pass]=x[j];
        #pragma unroll
        for(int k=0;k<4;k++){
            float z=vals[pass].v[k];
            if(add){
                z=add_residual(z,y[j*4+k],round);
                vals[pass].v[k]=z;
            }
            if(full){
                float d=z-s.mean;
                s.n=float(pass*4+k+1);
                s.mean+=d*(1.f/s.n);
                s.m2+=d*(z-s.mean);
            }else s.add(z);
        }
        if(add)x[j]=vals[pass];
    }
    // Preserve the two original reduction trees, including partial warps.
    if(full){
        #pragma unroll
        for(U d=16;d;d>>=1){
            if(d<c/4)s=combine_equal(s,{__shfl_down_sync(~0u,s.mean,d),__shfl_down_sync(~0u,s.m2,d),s.n});
        }
    }else s.warp();
    if(lane%32==0)groups[lane/32]=s;
    __syncthreads();
    if(lane==0){
        Moments a=groups[0];
        if(full && c>=256){
            Moments b=groups[1];
            if(c==512){a=combine_equal(a,groups[2]);b=combine_equal(b,groups[3]);}
            if(c==768){a=combine_256_128(a,groups[2]);b=combine_256_128(b,groups[3]);}
            a=combine_equal(a,b);
        }else{
            for(U j=1;j<blockDim.x/32;j++)a.merge(groups[j]);
        }
        groups[0]={a.mean,rsqrtf(a.m2/c+1.e-5f),0};
    }
    __syncthreads();
    #pragma unroll
    for(int pass=0;pass<2;pass++)if(pass<count){
        U j=lane+pass*128;
        Four weight=w[j], shift=bias[j];
        #pragma unroll
        for(int k=0;k<4;k++) y[j*4+k]=B(fmaf(weight.v[k],(vals[pass].v[k]-groups[0].mean)*groups[0].m2,shift.v[k]));
    }
}

KERNEL angles(float* table,U n,U period,U dim){
    FOR(i,n*32){
        U j=i%32,t=i/32;
        float phase=float(j<dim/4?t:t%period)*(1.f/powf(10000.f,float(j%(dim/4))/(dim/4)));
        table[2*i]=cosf(phase);
        table[2*i+1]=sinf(phase);
    }
}
// The low half of the packed word holds the first BF16.
__device__ U pack(float a,float b){
    U v;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(v) : "f"(b),"f"(a));
    return v;
}
__device__ U rotate(float x,float y,float r,const float* scale,const float* angle){
    float a=float(B(x*r))*scale[0], b=float(B(y*r))*scale[1];
    return pack(__fmul_rn(a,angle[0])-__fmul_rn(b,angle[1]),
                __fmul_rn(a,angle[1])+__fmul_rn(b,angle[0]));
}
__device__ U rotate_pair(const B* x,const float* scale,const float* angle,U lane,U dim){
    float e=lane<dim?float(x[lane]):0.f, f=lane+32<dim?float(x[lane+32]):0.f;
    float ss=e*e+f*f;
    #pragma unroll
    for(U s=1;s<32;s<<=1) ss+=__shfl_xor_sync(~0u,ss,s);
    float r=rsqrtf(__fmul_rn(ss,1.f/dim)+1.e-6f);
    if(2*lane>=dim)return 0;
    return rotate(float(x[2*lane]),float(x[2*lane+1]),r,scale+2*lane,angle);
}
// Narrow heads require zero padding before the 64-channel attention kernel.
KERNEL rotary(const B* x,U* wide,const float* qs,const float* ks,const float* table,U n,U len,U heads,U dim){
    FOR(i,n/2){
        U lane=i%32, head=n/64-1-i/32, j=head/heads, h=head%heads;
        U c=heads*dim, src=j*3*c+h*dim;
        const float* angle=table+(j%len)*64+lane*2;
        U q=rotate_pair(x+src,qs,angle,lane,dim);
        U k=rotate_pair(x+src+c,ks,angle,lane,dim);
        // Keep [token, Q/K/V, head, channel]. Only Q needs a permutation
        // for the two uint4 loads in each MMA lane.
        U col=lane/16*16+lane%4*4+lane%16/4;
        U* out=wide+(j*3*heads+h)*32;
        out[col]=q;
        out[heads*32+lane]=k;
        out[heads*64+lane]=2*lane<dim ? reinterpret_cast<const U*>(x+src+2*c)[lane] : 0;
    }
}
struct __align__(8) FourB { B v[4]; };
KERNEL residual(Four* even,Four* odd,const FourB* delta,U base,U freq,U c,U last){
    U block=gridDim.x-1-blockIdx.x, i=threadIdx.x;
    U period=freq ? freq : TICKS;
    U row=block+block/period*period;
    c/=4;
    U offset=pair_row(base+row,freq,6)*c;
    Four a=even[offset+i],b=odd[offset+i];
    FourB da=delta[row*c+i],db=delta[(row+period)*c+i];
    #pragma unroll
    for(int j=0;j<4;j++){
        a.v[j]+=float(da.v[j]);
        b.v[j]+=float(db.v[j]);
    }
    if(last){
        // Read both FP32 rows before packing the BF16 pair into even.
        #pragma unroll
        for(int j=0;j<4;j++){
            da.v[j]=B(a.v[j]);
            db.v[j]=B(b.v[j]);
        }
        __syncthreads();
        FourB* packed=reinterpret_cast<FourB*>(even)+2*offset;
        packed[i]=da;
        packed[c+i]=db;
    }else{
        even[offset+i]=a;
        odd[offset+i]=b;
    }
}
KERNEL activate(FourB* x,U n){
    FOR(off,n){
        U i=n-1-off;
        FourB a=x[i];
        #pragma unroll
        for(int k=0;k<4;k++) a.v[k]=B(gelu(float(a.v[k])));
        x[i]=a;
    }
}
// Each warp keeps 16 queries and their 64-channel output in registers.
// The key axis is streamed in 64-token tiles. Two adjacent BF16s fit in U.
__device__ void mma(float* d,U a0,U a1,U a2,U a3,U b0,U b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
// Four warps share a 64 x 64 tile. XOR the vector column with the low
// row bits so ldmatrix can read eight rows without shared-memory bank conflicts.
__device__ void copy_tile(uint4* dest,const uint4* src,U t,U len,U stride){
    // Each of the 128 threads copies one vector in each 16-row strip.
    U row=threadIdx.x/8, col=threadIdx.x%8;
    U index=threadIdx.x^(row%8);
    #pragma unroll
    for(U j=0;j<4;j++){
        U addr=__cvta_generic_to_shared(dest+index+j*128);
        const uint4* from=src+min(t+row+j*16,len-1)*stride+col;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(from):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
// Attention stages 8 vectors per row, the projections stage 4.
template<bool transpose,int width=8>
__device__ uint4 load_tile(const uint4* src,U row,U col){
    U index=row*width+(col^(row/(8/width)%width));
    U addr=__cvta_generic_to_shared(src+index);
    uint4 b;
    if(transpose)
        asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
          : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"r"(addr):"memory");
    else
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
          : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"r"(addr):"memory");
    return b;
}
// A nonzero mask is only used with at least 128 bins per slot.
// Thus a tile of up to 128 consecutive tokens can touch at most two slots.
__device__ bool unused_tile(U mask,U row,U count,U bins){
    if(!mask)return false;
    U first=row/bins%12,last=(row+count-1)/bins%12;
    return !(mask & ((1u<<first)|(1u<<last)));
}
KERNEL __launch_bounds__(128,4) attention(const uint4* q,U* y,U len,U heads,U dim,float logscale,U mask){
    __shared__ uint4 sk[512],sv[512];
    U lane=threadIdx.x%32, r=lane/4,p=lane%4;
    U groups=(len+63)/64;
    if(unused_tile(mask,blockIdx.x%groups*64,64,len/12))return;
    U head=blockIdx.x/groups, row=blockIdx.x%groups*64+threadIdx.x/32*16+r;
    U start=(head/heads*len*3*heads+head%heads)*8;
    U stride=24*heads;
    const uint4* k=q+heads*8;
    const uint4* v=k+heads*8;
    uint4 a[2][2];
    #pragma unroll
    for(int z=0;z<2;z++){
        U j=start+z*4+p;
        a[z][0]=q[j+min(row,len-1)*stride];
        a[z][1]=q[j+min(row+8,len-1)*stride];
    }
    float o[8][4]={};
    float hi[2]={-1.e30f,-1.e30f}, sum[2]={};
    // Overlap loading V with QK, then loading the next K with softmax and PV.
    copy_tile(sk,k+start,0,len,stride);
    for(U t=0;t<len;t+=64){
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        copy_tile(sv,v+start,t,len,stride);
        float s[8][4]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int z=0;z<2;z++){
                uint4 b=load_tile<false>(sk,j*8+lane%8,z*4+lane/8);
                mma(s[j],a[z][0].x,a[z][1].x,a[z][0].y,a[z][1].y,b.x,b.y);
                mma(s[j],a[z][0].z,a[z][1].z,a[z][0].w,a[z][1].w,b.z,b.w);
            }
        }
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(t+64<len) copy_tile(sk,k+start,t+64,len,stride);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int i=0;i<4;i++){
#ifdef NO_TILED_PROJECTIONS
                // The small model has an 8-wide head. SDPA rounds the
                // scaled score before converting it to base 2.
                if(dim==8){
                    float scaled=__fmul_rn(s[j][i],0.3535533905932738f);
                    s[j][i]=__fmul_rn(scaled,1.4426950408889634f);
                    continue;
                }
#endif
                s[j][i]=__fmul_rn(s[j][i],logscale);
            }
        }
        // All supported sequence lengths are even, including the last tile.
        if(t+64>len){
            #pragma unroll
            for(int j=0;j<8;j++){
                if(t+j*8+p*2>=len){
                    #pragma unroll
                    for(int i=0;i<4;i++) s[j][i]=-1.e30f;
                }
            }
        }
        // Every quartet of lanes owns two query rows.
        #pragma unroll
        for(int h=0;h<2;h++){
            float m=hi[h];
            #pragma unroll
            for(int j=0;j<8;j++){
                #pragma unroll
                for(int u=0;u<2;u++){
                    m=fmaxf(m,s[j][2*h+u]);
                }
            }
            m=fmaxf(m,__shfl_xor_sync(~0u,m,1));
            m=fmaxf(m,__shfl_xor_sync(~0u,m,2));
            float scale=exp2f(hi[h]-m);
            hi[h]=m;
            sum[h]=__fmul_rn(sum[h],scale);
            #pragma unroll
            for(int half_tile=0;half_tile<2;half_tile++){
                float acc=0;
                #pragma unroll
                for(int z=0;z<4;z++){
                    int j=half_tile*4+z;
                    #pragma unroll
                    for(int u=0;u<2;u++){
                        float &x=s[j][2*h+u];
                        x=exp2f(x-m);
                        acc+=x;
                        o[j][2*h+u]*=scale;
                    }
                }
                acc+=__shfl_xor_sync(~0u,acc,1);
                acc+=__shfl_xor_sync(~0u,acc,2);
                sum[h]+=acc;
            }
        }
        #pragma unroll
        for(int z=0;z<4;z+=2){
            U lo0=pack(s[2*z][0],s[2*z][1]),lo1=pack(s[2*z][2],s[2*z][3]);
            U hi0=pack(s[2*z+1][0],s[2*z+1][1]),hi1=pack(s[2*z+1][2],s[2*z+1][3]);
            U lo2=pack(s[2*z+2][0],s[2*z+2][1]),lo3=pack(s[2*z+2][2],s[2*z+2][3]);
            U hi2=pack(s[2*z+3][0],s[2*z+3][1]),hi3=pack(s[2*z+3][2],s[2*z+3][3]);
            #pragma unroll
            for(int j=0;j<8;j++){
                uint4 b=load_tile<true>(sv,z*16+lane,j);
                mma(o[j],lo0,lo1,hi0,hi1,b.x,b.y);
                mma(o[j],lo2,lo3,hi2,hi3,b.z,b.w);
            }
        }
    }
    #pragma unroll
    for(int h=0;h<2;h++){
        U token=row+h*8;
        if(token<len){
            U base=((head/heads*len+token)*heads+head%heads)*(dim/2)+p;
            float norm=1.f/sum[h];
            #pragma unroll
            for(int j=0;j<8;j++) if(4*j+p<dim/2) y[base+j*4]=pack(o[j][2*h]*norm,o[j][2*h+1]*norm);
        }
    }
}
// Transpose BF16 matrices in 32x32 tiles with coalesced reads and writes.
KERNEL transpose(const unsigned short* x,unsigned short* y,U rows,U cols){
    __shared__ U tile[32][33];
    U lane=threadIdx.x%32, warp=threadIdx.x/32, tiles=(cols+31)/32;
    U row=blockIdx.x/tiles*32, col=blockIdx.x%tiles*32;
    #pragma unroll
    for(U j=warp;j<32;j+=8)
        if(row+j<rows && col+lane<cols)
            tile[j][lane]=x[(row+j)*cols+col+lane];
    __syncthreads();
    #pragma unroll
    for(U j=warp;j<32;j+=8)
        if(col+j<cols && row+lane<rows)
            y[(col+j)*rows+row+lane]=tile[lane][j];
}
KERNEL expand_slots(Four* even,Four* odd,const B* bias,const float* embed,U c){
    // Index in vectors to keep large batches within 32-bit offsets.
    U base=blockIdx.x*(c/4);
    U ch=threadIdx.x*4, i=base+threadIdx.x;
    U j=blockIdx.x%6*(2*c)+ch;
    const B* x=reinterpret_cast<const B*>(even+base)+ch;
    Four a,b;
    #pragma unroll
    for(int u=0;u<4;u++){
        a.v[u]=float(x[u]+bias[j+u])+embed[j+u];
        b.v[u]=float(x[c+u]+bias[j+c+u])+embed[j+c+u];
    }
    // The pair of BF16 rows occupies precisely one FP32 row in even.
    __syncthreads();
    even[i]=a;
    odd[i]=b;
}
KERNEL select_slot(const B* x,B* y,U k,U n,U c){
    FOR(i,n)y[i]=x[(i/c*12+k)*c+i%c];
}
KERNEL join_streams(const B* x,const B* skip,const float* scale,const float* shift,
        float* a,float* b,U k,U n,U c,U film){
    FOR(i,n){
        U ch=k*c+i%c;
        float v=float(x[i]);
        a[i]=film ? __fmul_rn(v,scale[ch])+shift[ch] : v;
        b[i]=float(skip[i]);
    }
}
KERNEL interleave(const float* a,const float* b,const B* delta,B* y,U c){
    U row=gridDim.x-1-blockIdx.x, stream=row/TICKS%2;
    U token=row/(2*TICKS)*TICKS+row%TICKS;
    const float* x=(stream ? b : a)+token*c;
    y+=(token*2+stream)*c;
    for(U i=threadIdx.x;i<c;i+=blockDim.x)
        y[i]=B(x[i]+float(delta[row*c+i]));
}
KERNEL trim_band(const B* x,const B* bias,B* y,U c,U f,U start,U n,U left,U width,U stride,U readout){
    FOR(i,c*n*TICKS){
        if(readout){
            U ch=i/(n*TICKS);
            y[(ch*f+start)*TICKS+i%(n*TICKS)]=x[(ch*width+left)*TICKS+i%(n*TICKS)]+bias[ch];
        }else{
            U ch=i%c, t=i/c%TICKS, row=left+i/(c*TICKS);
            U src=stride ? ((row/stride*TICKS+t)*c+ch)*stride+row%stride : (ch*width+row)*TICKS+t;
            y[start*TICKS*c+i]=x[src]+bias[ch];
        }
    }
}
// One block per FFT frame. Reflect the padded window, never a neighbouring window.
KERNEL frame_audio(const float2* audio,const U* starts,float* x,U n,U hop,U segment,U size){
    U frame=blockIdx.x, channel=frame/TICKS;
    U start=starts[channel/2], padded=(TICKS-1)*hop;
    for(U i=threadIdx.x;i<n;i+=blockDim.x){
        U pos=frame%TICKS*hop+i;
        U j=pos<n/2 ? n/2-pos : pos-n/2;
        if(j>=padded)j=2*padded-2-j;
        float2 sample=(j<segment && start+j<size) ? audio[start+j] : make_float2(0.f,0.f);
        x[frame*n+i]=channel%2 ? sample.y : sample.x;
    }
}
KERNEL pack_spectrum(const float2* x,B* y,U bins,U n,float scale){
    FOR(i,n){
        U j=i/(TICKS*bins)*2*TICKS*bins+(i%bins)*TICKS+i/bins%TICKS;
        float2 z=x[i];
        y[j]=B(z.x*scale-z.y*0.f);
        y[j+bins*TICKS]=B(z.y*scale+z.x*0.f);
    }
}
KERNEL unpack_spectrum(const B* x,float2* y,U bins,U n,U offset){
    FOR(i,n){
        U j=i/(TICKS*bins)*2*TICKS*bins+(i%bins)*TICKS+i/bins%TICKS;
        y[offset+i]=make_float2(x[j],x[j+bins*TICKS]);
    }
}
KERNEL overlap(const float* x,float* y,U segment,U fft,U hop,U count,float scale){
    FOR(i,count*segment*2){
        U j=i/2%segment+fft/2;
        U ch=(i/2/segment)*2+i%2;
        float total=0.f;
        U first=j/fft==0?0:(j-fft)/hop+1;
        U last=min(j/hop+1,TICKS);
        for(U t=first;t<last;t++)total+=x[(ch*TICKS+t)*fft+j-t*hop]*scale;
        y[i]=total/float(last-first);
    }
}

#ifndef NO_TILED_PROJECTIONS
// QKV, the MLP and residuals share a 128-token by 64-channel projection. Each
// warp computes 32 rows, including all 64 channels of an attention head.
// Stage 32 columns at a time, alternating between two shared tiles.
template<int rows>
__device__ void stage_matrix(uint4* dest,const uint4* src,U n,U c,U k){
    #pragma unroll
    for(int j=0;j<rows/32;j++){
        U i=threadIdx.x+j*128, r=i/4;
        U addr=__cvta_generic_to_shared(dest+(i^(r/2%4)));
        const uint4* from=src+min(r,n-1)*(c/8)+i%4+k/8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(from):"memory");
    }
}
template<bool groups_of_four=false>
__device__ void project_tile(float d[2][8][4],const uint4* x,const uint4* w,U n,U c,U tiles_per_row){
    __shared__ uint4 tiles[2][768];
    U m=threadIdx.x/32*32;
    U start=blockIdx.x/tiles_per_row*128;
    U col=blockIdx.x%tiles_per_row*64;
    x+=start*(c/8);
    w+=col*(c/8);
    stage_matrix<128>(tiles[0],x,n-start,c,0);
    stage_matrix<64>(tiles[0]+512,w,64,c,0);
    asm volatile("cp.async.commit_group;":::"memory");
    for(U t=0;t<c/32;t++){
        const uint4* data=tiles[t%2];
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(t+1<c/32){
            uint4* next=tiles[1-t%2];
            stage_matrix<128>(next,x,n-start,c,(t+1)*32);
            stage_matrix<64>(next+512,w,64,c,(t+1)*32);
            asm volatile("cp.async.commit_group;":::"memory");
        }
        #pragma unroll
        for(int z=0;z<32;z+=16){
            U row=threadIdx.x%16, col=z/8+threadIdx.x/16%2;
            uint4 a[2],b[4];
            #pragma unroll
            for(int i=0;i<2;i++)a[i]=load_tile<false,4>(data,m+i*16+row,col);
            // For a float4 residual each lane needs two adjacent pairs.
            // Permute only output channels, never the dot-product axis.
            U wr=groups_of_four ? (row/2%4)*4+(row/8)*2+row%2 : row;
            #pragma unroll
            for(int h=0;h<4;h++)b[h]=load_tile<false,4>(data+512,h*16+wr,col);
            #pragma unroll
            for(int i=0;i<2;i++){
                #pragma unroll
                for(int h=0;h<4;h++){
                    mma(d[i][2*h],a[i].x,a[i].y,a[i].z,a[i].w,b[h].x,b[h].z);
                    mma(d[i][2*h+1],a[i].x,a[i].y,a[i].z,a[i].w,b[h].y,b[h].w);
                }
            }
        }
    }
}
// Time attention projects c -> c. The frequency MLP projects 4c -> c.
// Round the biased dot product to BF16 before adding it to the FP32 state.
KERNEL __launch_bounds__(128,4) project_add(const uint4* x,const uint4* w,const B* bias,
        Four* even,Four* odd,U n,U c,U base,U freq){
    U tiles=c/64;
    float d[2][8][4]={};
    project_tile<true>(d,x,w,n,freq?4*c:c,tiles);
    U col=blockIdx.x%tiles*64+threadIdx.x%4*4;
    U start=blockIdx.x/tiles*128+threadIdx.x/32*32+threadIdx.x%32/4;
    U period=freq ? freq : TICKS;
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int z=0;z<2;z++){
            U row=start+i*16+z*8;
            if(row>=n)continue;
            U r=base+row;
            Four* target=(r/period%2 ? odd : even)+pair_row(r,freq,6)*(c/4);
            #pragma unroll
            for(int j=0;j<4;j++){
                U k=col+j*16;
                Four a=target[k/4];
                #pragma unroll
                for(int u=0;u<4;u++)
                    a.v[u]+=float(B(d[i][2*j+u/2][2*z+u%2]+float(bias[k+u])));
                target[k/4]=a;
            }
        }
    }
}
KERNEL __launch_bounds__(128,4) project_linear(const uint4* x,const uint4* w,const B* bias,U* y,
        U n,U ci,U co,U mask,U freq){
    U tiles=co/64;
    if(unused_tile(mask,blockIdx.x/tiles*128,128,freq))return;
    float d[2][8][4]={};
    project_tile(d,x,w,n,ci,tiles);
    U col=blockIdx.x%tiles*64+threadIdx.x%4*2;
    U start=blockIdx.x/tiles*128+threadIdx.x/32*32+threadIdx.x%32/4;
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int h=0;h<8;h++){
            U j=col+h*8;
            float a=float(bias[j]),b=float(bias[j+1]);
            #pragma unroll
            for(int z=0;z<2;z++){
                U row=start+i*16+z*8;
                // The original bias addition rounds to BF16 before GELU.
                float lo=float(B(d[i][h][z*2]+a)),hi=float(B(d[i][h][z*2+1]+b));
                if(row<n)y[(row*co+j)/2]=ci<co ? pack(gelu(lo),gelu(hi)) : pack(lo,hi);
            }
        }
    }
}
KERNEL __launch_bounds__(128,4) qkv_rotary(const uint4* x,const uint4* w,const B* bias,U* y,
        U n,U c,const float* qs,const float* ks,const float* table,U len){
    U tiles=3*c/64;
    float d[2][8][4]={};
    project_tile(d,x,w,n,c,tiles);
    U col=blockIdx.x%tiles*64, side=col/c, l=threadIdx.x%4;
    U start=blockIdx.x/tiles*128+threadIdx.x/32*32+threadIdx.x%32/4;
    const float* scale=side==0 ? qs : ks;
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int z=0;z<2;z++){
            U row=start+i*16+z*8;
            U dst=(row*3*c+col)/2;
            float v[8][2];
            #pragma unroll
            for(int j=0;j<8;j++){
                #pragma unroll
                for(int u=0;u<2;u++){
                    v[j][u]=float(B(d[i][j][2*z+u]+float(bias[col+j*8+2*l+u])));
                }
            }
            if(side==2){
                if(row>=n)continue;
                #pragma unroll
                for(int j=0;j<8;j++)y[dst+j*4+l]=pack(v[j][0],v[j][1]);
                continue;
            }
            // Preserve rotate_pair's tree. A lane owns four pairs in each
            // half of a head. The four lanes of a row exchange adjacent sums.
            float sums[4];
            #pragma unroll
            for(int j=0;j<4;j++){
                float s0=v[j][0]*v[j][0]+v[j+4][0]*v[j+4][0];
                float s1=v[j][1]*v[j][1]+v[j+4][1]*v[j+4][1];
                sums[j]=s0+s1;
                sums[j]+=__shfl_xor_sync(~0u,sums[j],1);
                sums[j]+=__shfl_xor_sync(~0u,sums[j],2);
            }
            if(row>=n)continue;
            float ss=(sums[0]+sums[1])+(sums[2]+sums[3]);
            float r=rsqrtf(__fmul_rn(ss,1.f/64)+1.e-6f);
            const float* angle=table+(row%len)*64+2*l;
            #pragma unroll
            for(int h=0;h<2;h++){
                U vals[4];
                #pragma unroll
                for(int k=0;k<4;k++){
                    int j=h*4+k;
                    vals[k]=rotate(v[j][0],v[j][1],r,scale+j*8+2*l,angle+j*8);
                }
                if(side==0){
                    // Store the four adjacent pairs used by one MMA query load.
                    reinterpret_cast<uint4*>(y+dst)[h*4+l]=make_uint4(vals[0],vals[1],vals[2],vals[3]);
                }else{
                    #pragma unroll
                    for(int k=0;k<4;k++)y[dst+h*16+k*4+l]=vals[k];
                }
            }
        }
    }
}
#endif
// cuDNN backward data reads this kernel as [in, 3, 1, out].
KERNEL filter_nhwc(const B* x,B* y,U c,U n){
    FOR(i,n)y[i]=x[(i/(3*c)*c+i%c)*3+i/c%3];
}
