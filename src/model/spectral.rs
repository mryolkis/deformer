use super::*;
use crate::audio::Stereo;
use cudarc::cufft::{CudaFft, sys};

impl Gpu {
    // Reflected borders enclose the entire right-padded window.
    pub fn stft(&self, input: &[[f32; 2]], starts: &[usize]) -> Result<Vec<Bf>> {
        let (n, t, hop) = (self.cfg.fft, self.t, self.cfg.hop);
        let bins = n / 2 + 1;
        let batch = starts.len() * 2 * t;
        // Transfer the covered audio just once, including any overlapping parts.
        let first = starts[0];
        let last = (starts.last().unwrap() + self.cfg.segment).min(input.len());
        let positions = starts
            .iter()
            .map(|pos| (pos - first) as u32)
            .collect::<Vec<_>>();
        let data = self.stream.clone_htod(&input[first..last])?;
        let offsets = self.stream.clone_htod(&positions)?;
        let mut x = unsafe { self.stream.alloc::<f32>(n * batch)? };
        run!(
            self,
            "frame_audio",
            batch,
            256,
            &data,
            &offsets,
            &mut x,
            &(n as u32),
            &(hop as u32),
            &(self.cfg.segment as u32),
            &(data.len() as u32)
        );
        drop(data);
        drop(offsets);
        let plan = CudaFft::plan_1d(
            n as i32,
            sys::cufftType::CUFFT_R2C,
            batch as i32,
            self.stream.clone(),
        )?;
        // cuFFT and pack_spectrum each overwrite their complete output.
        let mut y = unsafe { self.stream.alloc::<sys::float2>(batch * bins)? };
        plan.exec_r2c(&x, &mut y)?;
        drop(x);
        let size = 2 * t * bins;
        let mut out = Vec::with_capacity(starts.len());
        for i in 0..starts.len() {
            let mut z = unsafe { self.stream.alloc::<B>(size * 2)? };
            let view = y.slice(i * size..(i + 1) * size);
            run!(
                self,
                "pack_spectrum",
                blocks(size),
                256,
                &view,
                &mut z,
                &(bins as u32),
                &(size as u32),
                &(n as f32).sqrt().recip()
            );
            out.push(z);
        }
        Ok(out)
    }
    // One inverse transform for the batch, laid out as [window, stem, sample].
    pub fn istft(&self, spectra: Vec<Bf>) -> Result<Stereo> {
        let (n, t, hop) = (self.cfg.fft, self.t, self.cfg.hop);
        let seg = self.cfg.segment;
        let bins = n / 2 + 1;
        let size = 2 * bins * t;
        let count = spectra.len();
        let batch = count * 2 * t;
        let plan = CudaFft::plan_1d(
            n as i32,
            sys::cufftType::CUFFT_C2R,
            batch as i32,
            self.stream.clone(),
        )?;
        // Convert the decoder's BF16 output directly into cuFFT's complex input.
        let mut x = unsafe { self.stream.alloc::<sys::float2>(batch * bins)? };
        for (i, s) in spectra.into_iter().enumerate() {
            ensure!(s.len() == size * 2);
            run!(
                self,
                "unpack_spectrum",
                blocks(size),
                256,
                &s,
                &mut x,
                &(bins as u32),
                &(size as u32),
                &((size * i) as u32)
            );
        }
        let mut y = unsafe { self.stream.alloc::<f32>(n * batch)? };
        plan.exec_c2r(&mut x, &mut y)?;
        drop(x);
        let mut z = unsafe { self.stream.alloc::<[f32; 2]>(seg * count)? };
        run!(
            self,
            "overlap",
            blocks(2 * z.len()),
            256,
            &y,
            &mut z,
            &(seg as u32),
            &(n as u32),
            &(hop as u32),
            &(count as u32),
            &(n as f32).sqrt().recip()
        );
        Ok(self.stream.clone_dtoh(&z)?)
    }
}
