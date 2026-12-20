//! DeFormer inference on NVIDIA GPUs. All kernels share a CUDA stream.
use self::attention::Sequence;
use crate::Message;
use crate::checkpoint::{self, Config, Tensor};
use anyhow::{Context, Result, ensure};
use cudarc::{
    cublaslt::CudaBlasLT,
    cudnn::{ConvBackwardData, ConvForward, Cudnn, sys::*},
    driver::*,
    nvrtc,
};
use cudnnTensorFormat_t::{CUDNN_TENSOR_NCHW as NCHW, CUDNN_TENSOR_NHWC as NHWC};
use half::bf16 as B;
use std::path::Path;
use std::{collections::HashMap, sync::Arc};
type Bf = CudaSlice<B>;
pub(crate) type Fp = CudaSlice<f32>;

struct Bands {
    before: [usize; 3],
    after: [usize; 3],
}
pub(crate) struct Gpu {
    pub cfg: Config,
    t: usize,
    latent_bins: usize,
    bands: Vec<Bands>,
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    dnn: Arc<Cudnn>,
    lt: CudaBlasLT,
    low: HashMap<String, Bf>,
    high: HashMap<String, Fp>,
}
fn blocks(n: usize) -> u32 {
    n.div_ceil(256).min(65535) as u32
}

// Kernels use contiguous buffers or views and checkpoint-derived strides.
// The launches, in-place updates and releases are ordered on the same stream.
macro_rules! run {
    ($g:expr,$name:literal,$grid:expr,$threads:expr,$($arg:expr),+ $(,)?) => {{
        let f=$g.module.load_function($name)?;
        let cfg=LaunchConfig{grid_dim:($grid as u32,1,1),block_dim:($threads,1,1),shared_mem_bytes:0};
        unsafe {$g.stream.launch_builder(&f)$(.arg($arg))+.launch(cfg)}?;
    }};
}

mod attention;
mod encoder;
mod spectral;

fn compile(t: usize, tiled: bool) -> Result<nvrtc::Ptx> {
    let source = format!("#define TICKS {t}u\n{}", include_str!("model/kernels.cu"));
    let mut opts = nvrtc::CompileOptions {
        arch: Some("compute_80"),
        options: vec!["--std=c++17".into()],
        ..Default::default()
    };
    if !tiled {
        opts.options.push("-DNO_TILED_PROJECTIONS".into());
    }
    // Older system installations can precede the bundled NVRTC on PATH.
    opts.options.push("--split-compile=4".into());
    match nvrtc::compile_ptx_with_opts(&source, opts.clone()) {
        Err(nvrtc::CompileError::CompileError { nvrtc: err, .. })
            if err.0 == nvrtc::sys::nvrtcResult::NVRTC_ERROR_INVALID_OPTION =>
        {
            opts.options.pop();
            nvrtc::compile_ptx_with_opts(&source, opts)
        }
        result => result,
    }
    .map_err(|e| anyhow::anyhow!("NVRTC: {e}"))
}

impl Gpu {
    pub fn load(ckpt: &Path, mut report: impl FnMut(Message) -> Result<()>) -> Result<Self> {
        std::thread::scope(|scope| {
            // All official checkpoints share one kernel configuration. Compile
            // it while verifying the file, before reading any of its contents.
            const FRAMES: usize = 174;
            let compiler =
                checkpoint::official(ckpt).map(|_| scope.spawn(|| compile(FRAMES, true)));
            // Driver and cuBLAS startup are independent of checkpoint I/O.
            let gpu = scope.spawn(|| -> Result<_> {
                let stream = CudaContext::new(0)?.default_stream();
                let lt = CudaBlasLT::new(stream.clone())?;
                Ok((stream, lt))
            });
            let path = checkpoint::resolve(ckpt, &mut report)?;
            report(Message::new(
                format!("Loading {} · CUDA", path.display()),
                format!("Загрузка {} · CUDA", path.display()),
            ))?;
            let (cfg, weights) = checkpoint::load(&path)?;
            let t = cfg.frames();
            let tiled = cfg.width >= 32 || cfg.dims.iter().any(|&c| c >= 32);
            let compiler = if let Some(compiler) = compiler {
                ensure!(
                    t == FRAMES && tiled,
                    "Unexpected official model configuration"
                );
                compiler
            } else {
                scope.spawn(move || compile(t, tiled))
            };
            let (stream, lt) = gpu
                .join()
                .map_err(|_| anyhow::anyhow!("CUDA initialization panicked"))??;
            stream.context().bind_to_thread()?;
            let dnn = Cudnn::new(stream.clone())?;
            let mut low = HashMap::new();
            let mut high = HashMap::new();
            for weight in weights {
                let (name, tensor) = weight?;
                let duplicate = match tensor {
                    Tensor::Bf16(v) => low.insert(name.clone(), stream.clone_htod(&v)?).is_some(),
                    Tensor::Fp32(v) => high.insert(name.clone(), stream.clone_htod(&v)?).is_some(),
                };
                ensure!(!duplicate, "Duplicate weight {name}");
            }
            let mut f = cfg.fft / 2 + 1;
            let mut bands = Vec::new();
            for _ in 1..cfg.dims.len() {
                let a = (f as f64 * 0.175).ceil() as usize;
                let b = (f as f64 * 0.567).ceil() as usize;
                let before = [a, b - a, f - b];
                let after = [a, (b - a).div_ceil(4), (f - b).div_ceil(16)];
                f = after.iter().sum();
                bands.push(Bands { before, after });
            }
            let ptx = compiler
                .join()
                .map_err(|_| anyhow::anyhow!("NVRTC compiler panicked"))??;
            let module = stream.context().load_module(ptx)?;
            Ok(Self {
                cfg,
                t,
                latent_bins: f,
                bands,
                stream,
                module,
                dnn,
                lt,
                low,
                high,
            })
        })
    }
    fn b(&self, name: &str, n: usize) -> Result<&Bf> {
        let w = self
            .low
            .get(name)
            .with_context(|| format!("Missing {name}"))?;
        ensure!(w.len() == n, "Wrong size for {name}");
        Ok(w)
    }
    fn f_len(&self, name: &str) -> Result<usize> {
        Ok(self
            .high
            .get(name)
            .with_context(|| format!("Missing {name}"))?
            .len())
    }
    fn f(&self, name: &str, n: usize) -> Result<&Fp> {
        ensure!(self.f_len(name)? == n, "Wrong size for {name}");
        Ok(&self.high[name])
    }
    #[cfg(test)]
    fn fp(&self, x: &Bf) -> Result<Fp> {
        let n = x.len();
        let mut y = unsafe { self.stream.alloc(n)? };
        run!(self, "to_float", blocks(n), 256, x, &mut y, &(n as u32));
        Ok(y)
    }
    fn transpose(&self, x: CudaView<'_, B>, mut y: CudaViewMut<'_, B>, rows: usize) -> Result<()> {
        ensure!(x.len() == y.len() && x.len().is_multiple_of(rows));
        let cols = x.len() / rows;
        run!(
            self,
            "transpose",
            rows.div_ceil(32) * cols.div_ceil(32),
            256,
            &x,
            &mut y,
            &(rows as u32),
            &(cols as u32)
        );
        Ok(())
    }
    fn skip_sizes(&self) -> impl Iterator<Item = usize> + '_ {
        self.bands
            .iter()
            .zip(&self.cfg.dims[1..])
            .map(|(band, c)| c * band.after.iter().sum::<usize>() * self.t)
    }

    pub fn batch_size(&self, requested: usize) -> Result<usize> {
        if requested == 1 {
            return Ok(1);
        }
        let (free, _) = self.stream.context().mem_get_info()?;
        // The two FP32 De-Mix buffers and the BF16 skips dominate the peak.
        // Leave at least 1 GiB for workspaces, the CUDA pool and other GPU users.
        let state = 12 * self.latent_bins * self.t * self.cfg.width * size_of::<f32>();
        let skips = self.skip_sizes().sum::<usize>() * size_of::<B>();
        let available = free.saturating_sub((free / 5).max(1 << 30));
        Ok(requested.min((available / (state + skips)).max(1)))
    }

    // Keep the original per-window cuBLASLt shape and write straight into
    // this window's part of the shared state. Two BF16 slots fit in one FP32 slot.
    fn project_slots(&self, x: Bf, c: usize, mut state: CudaViewMut<'_, f32>) -> Result<()> {
        let mut h = unsafe { self.stream.alloc(x.len())? };
        self.transpose(x.slice(..), h.slice_mut(..), c)?;
        drop(x);
        let w = self.cfg.width;
        let y = unsafe { state.transmute_mut::<B>(2 * state.len()) }.unwrap();
        let weight = self.b("bottleneck.expand.weight", c * 12 * w)?;
        self.matmul(h.as_view(), weight, None, c, true, y)
    }
    // Keep the batched convolutions, then materialize one stem at a time.
    fn up(
        &self,
        mut xs: Vec<Bf>,
        level: usize,
        k: usize,
    ) -> Result<impl Iterator<Item = Result<Bf>> + '_> {
        let i = self.bands.len() - 1 - level;
        let p = if level == 0 {
            format!("upsamplers.{i}.slots.{k}")
        } else {
            format!("upsamplers.{i}")
        };
        let (ci, co) = (self.cfg.dims[level + 1], self.cfg.dims[level]);
        let bands = &self.bands[level];
        let f = bands.before.iter().sum::<usize>();
        let count = xs.len();
        let size = ci * bands.after.iter().sum::<usize>() * self.t;
        ensure!(xs.iter().all(|x| x.len() == size));

        // Keep cuDNN's original batch for the overlapping low band and all
        // three final convolutions. Other bands have stride == kernel height.
        let (batch, conv_bands) = if level == 0 { (1, 3) } else { (12, 1) };
        ensure!((1..=batch).contains(&count));
        // Only level 1 can use NHWC without changing cuDNN's accumulation
        // order. In particular, keep the deepest Paper block in NCHW.
        let layout = if level == 1 { NHWC } else { NCHW };
        let mut expanded = Vec::with_capacity(conv_bands);
        let mut start = 0;
        for j in 0..conv_bands {
            let n = bands.after[j];
            let size = ci * n * self.t;
            let mut band = if count < batch {
                self.stream.alloc_zeros::<B>(batch * size)?
            } else {
                unsafe { self.stream.alloc::<B>(batch * size)? }
            };
            for (r, x) in xs.iter_mut().enumerate() {
                let mut dst = band.slice_mut(r * size..(r + 1) * size);
                let src = x.slice(start..start + size);
                if layout == NHWC {
                    self.stream.memcpy_dtod(&src, &mut dst)?;
                } else {
                    self.transpose(src, dst, n * self.t)?;
                }
                if level != 0 {
                    // Release the low band before cuDNN allocates its workspace.
                    *x = self.stream.clone_dtod(&x.slice(size..))?;
                }
            }
            start += size;
            expanded.push(self.conv(
                &band,
                &format!("{p}.band_convs.{j}"),
                [batch, ci, n, self.t],
                [co, [3, 4, 16][j], 1],
                [1, 4, 16][j],
                [0, 0],
                Some(layout),
            )?);
        }
        Ok(xs.into_iter().enumerate().map(move |(r, x)| {
            let mut target = unsafe { self.stream.alloc::<B>(co * f * self.t)? };
            let mut src = 0;
            let mut dst = 0;
            for (j, m) in bands.before.into_iter().enumerate() {
                let name = format!("{p}.band_convs.{j}");
                let stride = [1, 4, 16][j];
                let n = bands.after[j];
                let width = (n - 1) * stride + [3, 4, 16][j];
                let size = co * width * self.t;
                let mut projected;
                let (view, spread) = if let Some(y) = expanded.get(j) {
                    (y.slice(r * size..(r + 1) * size), u32::from(layout == NHWC))
                } else {
                    // Without overlap each input row projects independently to
                    // [channel, stride]. Keep the BF16 rounding before the bias.
                    let end = src + n * self.t * ci;
                    projected = unsafe { self.stream.alloc::<B>(size)? };
                    let w = self.b(&format!("{name}.weight"), ci * co * stride)?;
                    self.matmul(
                        x.slice(src..end),
                        w,
                        None,
                        ci,
                        false,
                        projected.as_view_mut(),
                    )?;
                    src = end;
                    (projected.as_view(), stride as u32)
                };
                run!(
                    self,
                    "trim_band",
                    blocks(co * m * self.t),
                    256,
                    &view,
                    self.b(&format!("{name}.bias"), co)?,
                    &mut target,
                    &(co as u32),
                    &(f as u32),
                    &(dst as u32),
                    &(m as u32),
                    &(((width - m) / 2) as u32),
                    &(width as u32),
                    &spread,
                    &u32::from(level == 0)
                );
                dst += m;
            }
            Ok(target)
        }))
    }

    fn fuse(&self, h: Bf, skip: &Bf, level: usize, k: usize) -> Result<Bf> {
        let i = self.bands.len() - 1 - level;
        let c = self.cfg.dims[level + 1];
        let n = h.len();
        ensure!(skip.len() == n);
        let p = format!("fusions.{i}");
        // Keep the projection over all frequencies. A 40-bin tail on Paper
        // selects a different cuBLASLt reduction if projected on its own.
        let mut pair = unsafe { self.stream.alloc::<B>(2 * n)? };
        let width = *self.cfg.dims.last().unwrap();
        let scale = self.f("bottleneck.affine_scale", 12 * width)?;
        let shift = self.f("bottleneck.affine_shift", 12 * width)?;
        // Stage only the 64 frequencies used by each attention batch.
        let step = 64 * self.t * c;
        for start in (0..n).step_by(step) {
            let end = n.min(start + step);
            let len = end - start;
            let mut a = unsafe { self.stream.alloc::<f32>(len)? };
            let mut b = unsafe { self.stream.alloc::<f32>(len)? };
            run!(
                self,
                "join_streams",
                blocks(len),
                256,
                &h.slice(start..end),
                &skip.slice(start..end),
                scale,
                shift,
                &mut a,
                &mut b,
                &(k as u32),
                &(len as u32),
                &(c as u32),
                &u32::from(i == 0)
            );
            self.rows(
                &mut [a, b],
                Sequence::Fusion {
                    round: i != 0,
                    pair: pair.slice_mut(2 * start..2 * end),
                },
                c,
                &format!("{p}.attn"),
                Some(&format!("{p}.mlp")),
            )?;
        }
        drop(h);
        self.linear(&pair, &format!("{p}.proj"), 2 * c, c)
    }

    // The batch is window-major throughout. Convolutions retain their original
    // shapes while De-Mix operates on all independent windows in one state.
    pub fn forward(
        &self,
        windows: Vec<Bf>,
        ids: &[usize],
        check: &impl Fn() -> Result<()>,
        mut report: impl FnMut(f32),
    ) -> Result<Vec<Bf>> {
        let batch = windows.len();
        let c = *self.cfg.dims.last().unwrap();
        let f = self.latent_bins;
        let w = self.cfg.width;
        let slot_size = f * self.t * w;
        let state_size = 6 * slot_size;
        let mut skips = Vec::with_capacity(self.bands.len());
        for size in self.skip_sizes() {
            let mut level = Vec::with_capacity(batch);
            for _ in 0..batch {
                level.push(unsafe { self.stream.alloc::<B>(size)? });
            }
            skips.push(level);
        }
        let mut even = unsafe { self.stream.alloc::<f32>(batch * state_size)? };
        // Prime the pool for the odd half before small temporaries fragment
        // it. The encoder can use these pages until both halves are needed.
        drop(unsafe { self.stream.alloc::<f32>(batch * state_size)? });
        let states = even.as_view_mut().chunks_exact_mut(state_size);
        for (r, (mut h, state)) in windows.into_iter().zip(states).enumerate() {
            check()?;
            for (i, skip) in skips.iter_mut().enumerate() {
                h = self.encode(h, i, &mut skip[r])?;
            }
            self.project_slots(h, c, state)?;
        }
        let mut odd = unsafe { self.stream.alloc::<f32>(batch * state_size)? };
        run!(
            self,
            "expand_slots",
            batch * state_size / w,
            (w / 4) as u32,
            &mut even,
            &mut odd,
            self.b("bottleneck.expand.bias", 12 * w)?,
            self.f("bottleneck.embed", 12 * w)?,
            &(w as u32)
        );
        let mut x = [even, odd];
        ensure!(ids.iter().all(|&k| k < 12));
        let selected = ids.iter().fold(0u32, |mask, &k| mask | (1 << k));
        let total = (batch * (self.cfg.layers + ids.len() * skips.len())) as f32;
        let mut done = 0;
        for i in 0..self.cfg.layers {
            check()?;
            let p = format!("bottleneck.blocks.{i}");
            self.rows(&mut x, Sequence::Time, w, &format!("{p}.time_attn"), None)?;
            self.rows(
                &mut x,
                Sequence::Frequency {
                    bins: f,
                    output_mask: (i + 1 == self.cfg.layers).then_some(selected),
                },
                w,
                &format!("{p}.freq_attn"),
                Some(&format!("{p}.mlp")),
            )?;
            done += batch;
            report(done as f32 / total);
        }
        // The last residual packs the BF16 input of contract into the even buffer.
        let [packed, odd] = x;
        drop(odd);
        let count = batch * ids.len();
        let mut inputs = Vec::with_capacity(count);
        for window in packed.as_view().chunks_exact(state_size) {
            for &k in ids {
                check()?;
                let mut slot = unsafe { self.stream.alloc::<B>(slot_size)? };
                run!(
                    self,
                    "select_slot",
                    blocks(slot_size),
                    256,
                    &window,
                    &mut slot,
                    &(k as u32),
                    &(slot_size as u32),
                    &(w as u32)
                );
                inputs.push(self.linear(&slot, "bottleneck.contract", w, c)?);
            }
        }
        drop(packed);
        for level in (1..skips.len()).rev() {
            let skip = skips.pop().unwrap();
            let mut next = Vec::with_capacity(count);
            for (j, h) in inputs.into_iter().enumerate() {
                check()?;
                let k = ids[j % ids.len()];
                next.push(self.fuse(h, &skip[j / ids.len()], level, k)?);
                done += 1;
                report(done as f32 / total);
            }
            drop(skip);
            // Fill the fixed 12-row cuDNN batch with stems from successive
            // windows. Only the last group can require zero padding.
            inputs = Vec::with_capacity(count);
            let mut rest = next.into_iter();
            while rest.len() != 0 {
                let group = rest.by_ref().take(12).collect();
                for h in self.up(group, level, 0)? {
                    if level > 1 {
                        inputs.push(h?);
                        continue;
                    }
                    // Finish each stem immediately, retaining only one full-width result.
                    check()?;
                    let j = inputs.len();
                    let k = ids[j % ids.len()];
                    let fused = self.fuse(h?, &skips[0][j / ids.len()], 0, k)?;
                    for result in self.up(vec![fused], 0, k)? {
                        inputs.push(result?);
                    }
                    done += 1;
                    report(done as f32 / total);
                }
            }
        }
        Ok(inputs)
    }
}
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU and official S weights"]
fn benchmark_s() -> Result<()> {
    benchmark("s")
}
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU and official M weights"]
fn benchmark_m() -> Result<()> {
    benchmark("m")
}
#[cfg(test)]
fn benchmark(model: &str) -> Result<()> {
    crate::prepare_cuda(&std::sync::atomic::AtomicBool::new(false), |_| {})?;
    let g = Gpu::load(
        Path::new(&format!("models/deformer_{model}.pt")),
        |_| Ok(()),
    )?;
    let (a, sr) = crate::audio::read(Path::new("tests/fixtures/s.wav"))?;
    ensure!(a.len() == 176400 && sr == 44100);
    let mut x = g.stft(&a, &[0])?.pop().unwrap();
    let ids = (0..12).collect::<Vec<_>>();
    let mut times = vec![];
    if let Some(spec) = std::env::var_os("DEFORMER_BENCH_SPECTRUM") {
        x = g.stream.clone_htod(
            &std::fs::read(spec)?
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .map(B::from_f32)
                .collect::<Vec<_>>(),
        )?;
    }
    g.stream.synchronize()?;
    for i in 0..4 {
        let now = std::time::Instant::now();
        let out = g.forward(vec![g.stream.clone_dtod(&x)?], &ids, &|| Ok(()), |_| {})?;
        // Preserve the original benchmark's FP32 host transfer.
        let out = out.iter().map(|s| g.fp(s)).collect::<Result<Vec<_>>>()?;
        let specs = out
            .iter()
            .map(|s| g.stream.clone_dtoh(s))
            .collect::<Result<Vec<_>, _>>()?;
        g.stream.synchronize()?;
        let t = now.elapsed().as_secs_f64();
        println!("pass {i}: {t:.6} s");
        if i > 0 {
            times.push(t);
        }
        ensure!(specs.iter().flatten().all(|v| v.is_finite()));
    }
    times.sort_by(f64::total_cmp);
    println!("median {:.6} s", times[1]);
    Ok(())
}
