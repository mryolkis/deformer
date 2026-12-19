use super::*;
use cudarc::cublaslt::{Matmul, MatmulConfig};

pub(super) enum Sequence<'a> {
    Time,
    Frequency {
        bins: usize,
        last: bool,
    },
    Fusion {
        round: bool,
        pair: CudaViewMut<'a, B>,
    },
}

impl Gpu {
    pub(super) fn linear(&self, x: &Bf, p: &str, ci: usize, co: usize) -> Result<Bf> {
        ensure!(x.len() % ci == 0);
        // beta = 0, so cuBLASLt overwrites the entire output.
        let mut y = unsafe { self.stream.alloc::<B>(x.len() / ci * co)? };
        self.linear_into(x.as_view(), p, ci, co, &mut y.as_view_mut())?;
        Ok(y)
    }

    fn linear_into(
        &self,
        x: CudaView<'_, B>,
        p: &str,
        ci: usize,
        co: usize,
        y: &mut CudaViewMut<'_, B>,
    ) -> Result<()> {
        let w = self.b(&format!("{p}.weight"), ci * co)?;
        let bias = self.b(&format!("{p}.bias"), co)?;
        // Both De-Mix projections round the matrix product before the bias.
        // expand_slots adds its bias when splitting the paired rows.
        let contract = p == "bottleneck.contract";
        self.matmul(x, w, (!contract).then_some(bias), ci, true, y.slice_mut(..))?;
        if contract {
            let n = y.len();
            run!(
                self,
                "bias_add",
                blocks(n),
                256,
                y,
                bias,
                &(n as u32),
                &(co as u32),
                &1u32
            );
        }
        Ok(())
    }

    pub(super) fn matmul(
        &self,
        x: CudaView<'_, B>,
        w: &Bf,
        bias: Option<&Bf>,
        ci: usize,
        transpose: bool,
        mut y: CudaViewMut<'_, B>,
    ) -> Result<()> {
        let rows = x.len() / ci;
        let co = w.len() / ci;
        ensure!(x.len() == rows * ci && w.len() == ci * co && y.len() == rows * co);
        ensure!(bias.is_none_or(|b| b.len() == co));
        // cuBLASLt views the contiguous row-major tensors as column-major transposes.
        let cfg = MatmulConfig {
            transa: transpose,
            transb: false,
            transc: false,
            m: co as u64,
            n: rows as u64,
            k: ci as u64,
            alpha: 1.,
            beta: 0.,
            lda: if transpose { ci } else { co } as i64,
            ldb: ci as i64,
            ldc: co as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        let bias = bias.map(|b| b.as_view());
        unsafe {
            self.lt
                .matmul(cfg, &w.as_view(), &x, &mut y, bias.as_ref(), None)
        }?;
        Ok(())
    }

    pub(super) fn rows(
        &self,
        x: &mut [Fp; 2],
        mut sequence: Sequence<'_>,
        c: usize,
        attn: &str,
        mlp: Option<&str>,
    ) -> Result<()> {
        // The two buffers hold alternating slots in De-Mix and the two
        // input streams in a fusion block.
        let last = matches!(sequence, Sequence::Frequency { last: true, .. });
        let (len, period, freq, round) = match sequence {
            Sequence::Time => (12 * self.t, self.t, 0, false),
            Sequence::Frequency { bins, .. } => (12 * bins, bins, bins as u32, false),
            Sequence::Fusion { round, .. } => (2 * self.t, self.t, 0, round),
        };
        let slots = len / period;
        let [even, odd] = x;
        let size = even.len() + odd.len();
        ensure!(even.len() == odd.len() && size.is_multiple_of(len * c));
        let dim = self.f_len(&format!("{attn}.attn.q_norm.scale"))?;
        // layer_norm processes four channels per lane with at most eight warps.
        ensure!(
            c <= 1024 && (4..=64).contains(&dim) && dim.is_multiple_of(4) && c.is_multiple_of(dim)
        );
        let rows = size / (len * c);
        let rows_per_window = match sequence {
            Sequence::Time => self.latent_bins,
            Sequence::Frequency { .. } => self.t,
            Sequence::Fusion { .. } => rows,
        };
        ensure!(rows > 0 && rows.is_multiple_of(rows_per_window));
        // More independent rows per launch for multi-window De-Mix. Keep
        // the smaller workspace for a single window and for narrow models.
        let paper_freq = c == 896 && freq != 0;
        let step = match sequence {
            Sequence::Fusion { .. } => rows,
            _ if paper_freq || (rows > rows_per_window && c >= 32) => 12,
            _ => 3,
        };
        let mut table = unsafe { self.stream.alloc::<f32>(len * 64)? };
        run!(
            self,
            "angles",
            blocks(len * 32),
            256,
            &mut table,
            &(len as u32),
            &(period as u32),
            &(dim as u32)
        );
        let p = format!("{attn}.attn");
        let heads = c / dim;
        // The MLP expansion fits in the same space as norm and QKV together.
        let capacity = step.min(rows) * len * c;
        let mut scratch = unsafe { self.stream.alloc::<B>(4 * capacity)? };
        // Narrow heads use the projection buffer for padding until attention finishes.
        let output = if dim == 64 {
            capacity
        } else {
            capacity / dim * 64 * 3
        };
        let mut projection = unsafe { self.stream.alloc::<B>(output)? };
        // Paper's last six frequency-attention rows need their own cuBLASLt
        // reduction in every window, even in the middle of a batch.
        let group = if paper_freq { self.t } else { rows };
        let mut r = 0;
        while r < rows {
            let base = (r * len) as u32;
            let batch = (group - r % group).min(step);
            r += batch;
            let tokens = batch * len;
            let n = tokens * c;
            let padded = tokens * heads * 64;
            // The first normalization writes all tokens without reading buf.
            let mut a = scratch.slice_mut(..4 * n);
            let (mut norm, mut qkv) = a.split_at_mut(n);
            let mut project = |buf: &mut CudaViewMut<'_, B>, path: &str, add: bool| -> Result<()> {
                ensure!(buf.len() == n);
                run!(
                    self,
                    "layer_norm",
                    tokens,
                    (c / 4).next_multiple_of(32) as u32,
                    &mut *even,
                    &mut *odd,
                    self.f(&format!("{path}.norm.weight"), c)?,
                    self.f(&format!("{path}.norm.bias"), c)?,
                    buf,
                    &base,
                    &freq,
                    &(slots as u32),
                    &(c as u32),
                    &u32::from(add),
                    &u32::from(round)
                );
                Ok(())
            };
            project(&mut norm, attn, false)?;
            let qs = self.f(&format!("{p}.q_norm.scale"), dim)?;
            let ks = self.f(&format!("{p}.k_norm.scale"), dim)?;
            // The tiled projection covers one complete 64-channel head.
            let input = if dim == 64 {
                run!(
                    self,
                    "qkv_rotary",
                    tokens.div_ceil(128) * 3 * heads,
                    128,
                    &norm.slice(..),
                    self.b(&format!("{p}.qkv.weight"), 3 * c * c)?,
                    self.b(&format!("{p}.qkv.bias"), 3 * c)?,
                    &mut qkv,
                    &(tokens as u32),
                    &(c as u32),
                    qs,
                    ks,
                    &table,
                    &(len as u32)
                );
                qkv.slice(..)
            } else {
                self.linear_into(norm.slice(..), &format!("{p}.qkv"), c, c * 3, &mut qkv)?;
                run!(
                    self,
                    "rotary",
                    blocks(padded / 2),
                    256,
                    &qkv.slice(..),
                    &mut projection,
                    qs,
                    ks,
                    &table,
                    &(padded as u32),
                    &(len as u32),
                    &(heads as u32),
                    &(dim as u32)
                );
                projection.slice(..3 * padded)
            };
            let scale = (dim as f32).sqrt().recip() * std::f32::consts::LOG2_E;
            run!(
                self,
                "attention",
                batch * heads * len.div_ceil(64),
                128,
                &input,
                &mut norm,
                &(len as u32),
                &(heads as u32),
                &(dim as u32),
                &scale
            );
            let mut delta = projection.slice_mut(..n);
            self.linear_into(norm.slice(..), &format!("{p}.out"), c, c, &mut delta)?;
            if let Some(p) = mlp {
                project(&mut delta, p, true)?;
                if c.is_multiple_of(32) {
                    run!(
                        self,
                        "mlp_gelu",
                        tokens.div_ceil(128) * (c / 16),
                        128,
                        &delta.slice(..),
                        self.b(&format!("{p}.mlp.0.weight"), 4 * c * c)?,
                        self.b(&format!("{p}.mlp.0.bias"), 4 * c)?,
                        &mut a,
                        &(tokens as u32),
                        &(c as u32)
                    );
                } else {
                    self.linear_into(delta.slice(..), &format!("{p}.mlp.0"), c, c * 4, &mut a)?;
                    run!(self, "activate", blocks(n), 256, &mut a, &(n as u32));
                }
                self.linear_into(a.slice(..), &format!("{p}.mlp.2"), 4 * c, c, &mut delta)?;
            }
            let delta = delta.slice(..);
            if let Sequence::Fusion { pair, .. } = &mut sequence {
                ensure!(pair.len() == size);
                run!(
                    self,
                    "interleave",
                    tokens,
                    256,
                    &*even,
                    &*odd,
                    &delta,
                    &mut *pair,
                    &(c as u32)
                );
            } else {
                run!(
                    self,
                    "residual",
                    tokens / 2,
                    (c / 4) as u32,
                    &mut *even,
                    &mut *odd,
                    &delta,
                    &base,
                    &freq,
                    &(c as u32),
                    &u32::from(last)
                );
            }
        }
        Ok(())
    }
}
