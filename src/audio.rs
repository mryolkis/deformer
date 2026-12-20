use anyhow::{Context, Result, bail, ensure};
use flacenc::{component::BitRepr, error::Verify};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_NULL, DecoderOptions},
    errors::Error,
    formats::FormatOptions,
    io::MediaSourceStream,
    probe::Hint,
};

use crate::Format;

pub type Stereo = Vec<[f32; 2]>;

pub fn read(path: &Path) -> Result<(Stereo, u32)> {
    let source = MediaSourceStream::new(Box::new(File::open(path)?), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }
    let opts = FormatOptions {
        enable_gapless: true,
        ..Default::default()
    };
    let mut reader = symphonia::default::get_probe()
        .format(&hint, source, &opts, &Default::default())?
        .format;
    let track = reader
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("No audio track")?;
    let id = track.id;
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let mut output = Vec::new();
    let mut rate = 0;
    loop {
        let packet = match reader.next_packet() {
            Ok(packet) => packet,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != id {
            continue;
        }
        let audio = decoder.decode(&packet)?;
        let spec = *audio.spec();
        ensure!(
            rate == 0 || rate == spec.rate,
            "Sample rate changed mid-stream"
        );
        rate = spec.rate;
        let channels = spec.channels.count();
        ensure!(
            matches!(channels, 1 | 2),
            "Expected mono or stereo, got {channels} channels"
        );
        let mut buf = SampleBuffer::<f32>::new(audio.capacity() as u64, spec);
        buf.copy_interleaved_ref(audio);
        output.extend(
            buf.samples()
                .chunks_exact(channels)
                .map(|p| [p[0], p[channels - 1]]),
        );
    }
    ensure!(
        !output.is_empty() && (1000..=384000).contains(&rate),
        "Empty audio or invalid sample rate"
    );
    ensure!(
        output.iter().flatten().all(|v| v.is_finite()),
        "Non-finite audio samples"
    );
    Ok((output, rate))
}

pub fn write(
    path: &Path,
    samples: &[[f32; 2]],
    rate: u32,
    format: Format,
    overwrite: bool,
) -> Result<()> {
    ensure!(
        samples.iter().flatten().all(|v| v.is_finite()),
        "Non-finite model output"
    );
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().context("Missing output folder")?)?;
    match format {
        Format::Wav => {
            ensure!(
                samples.len() < (u32::MAX as usize - 128) / 8,
                "WAV exceeds 4 GiB"
            );
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut wav = hound::WavWriter::new(BufWriter::new(tmp.as_file_mut()), spec)?;
            for &v in samples.iter().flatten() {
                wav.write_sample(v)?;
            }
            wav.finalize()?;
        }
        Format::Flac => {
            let pcm: Vec<i32> = samples
                .iter()
                .flatten()
                .map(|&x| (x * 8_388_608.).round().clamp(-8_388_608., 8_388_607.) as i32)
                .collect();
            let config = flacenc::config::Encoder::default()
                .into_verified()
                .map_err(|(_, e)| anyhow::anyhow!("{e}"))?;
            let src = flacenc::source::MemSource::from_samples(&pcm, 2, 24, rate as usize);
            let mut stream = flacenc::encode_with_fixed_block_size(&config, src, config.block_size)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            // Fixed-block FLAC excludes the final short frame from STREAMINFO's
            // minimum. Otherwise readers may mistake it for variable blocking.
            stream
                .stream_info_mut()
                .set_block_sizes(config.block_size, config.block_size)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut sink = flacenc::bitsink::ByteSink::new();
            if let Err(e) = stream.write(&mut sink) {
                bail!("FLAC encoding error: {e:?}");
            }
            tmp.write_all(sink.as_slice())?;
        }
    }
    if overwrite {
        tmp.persist(path)?;
    } else {
        tmp.persist_noclobber(path)?;
    }
    Ok(())
}

// PyTorch CPU sin/cos on the bounded interval used by both Hann windows.
// Reduce to [-pi/2, pi/2] in double precision before rounding to float.
// The odd polynomial was fitted to the rounding intervals of torch.sin
// and torch.cos (2.5.1, AVX2). Host libm differs by an ulp on some taps.
fn trig(x: f32, cosine: bool) -> f32 {
    let x = f64::from(x);
    let shift = if cosine { 0.5 } else { 0. };
    let n = (x / std::f64::consts::PI + shift).round_ties_even();
    let k = n - shift;
    let r = (x - k * std::f64::consts::PI) - k * 1.2246467991473532e-16;
    let z = r * r;
    let p = -0.16666659550426324
        + z * (0.008333066246064858 + z * (-0.00019809602901330688 + z * 0.0000026057806373878607));
    let v = (r + r * z * p) as f32;
    if n as i32 & 1 == 0 { v } else { -v }
}

pub fn hann(segment: usize) -> Vec<f32> {
    let step = (std::f64::consts::TAU / segment as f64) as f32;
    (0..segment)
        .map(|i| (0.5 - 0.5 * trig(step * i as f32, true)).max(0.01))
        .collect()
}

pub fn resample(input: Stereo, from: u32, to: u32) -> Stereo {
    if from == to {
        return input;
    }
    let (mut a, mut b) = (from, to);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let (src, dst) = ((from / a) as usize, (to / a) as usize);

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn vectorized(input: Stereo, src: usize, dst: usize) -> Stereo {
            if src == 1 || dst == 1 {
                sinc::<1>(input, src, dst)
            } else {
                sinc::<16>(input, src, dst)
            }
        }
        // Both features are checked above. No target-specific build flags needed.
        return unsafe { vectorized(input, src, dst) };
    }
    sinc::<1>(input, src, dst)
}

// Six-zero-crossing Hann-windowed sinc. Each lane computes an independent
// output phase in the same FP32 convolution order as torchaudio.
#[inline(always)]
fn sinc<const N: usize>(mut input: Stereo, src: usize, dst: usize) -> Stereo {
    let base = 0.99 * dst.min(src) as f64;
    let scale = (base / src as f64) as f32;
    let width = (6. * src as f64 / base).ceil() as usize;
    // torchaudio applies ceil to a float32 tensor, then slices the conv1d
    // output. Rounding just before ceil can move the song's final window.
    let target = ((input.len() * dst) as f64 / src as f64) as f32;
    let count = (target.ceil() as usize).min((input.len() / src + 1) * dst);
    let tap = |t: f32| {
        let x = t.clamp(-6., 6.) * std::f32::consts::PI;
        let window = trig(x / 12., true);
        let sinc = if x == 0. { 1. } else { trig(x, false) / x };
        sinc * (window * window * scale)
    };
    let mut filters = Vec::new();
    for phase in (0..dst.min(count)).step_by(N) {
        let start = phase * src / dst;
        let end = ((phase + N).min(dst) * src).div_ceil(dst) + 2 * width;
        let mut weights = Vec::<[f32; N]>::with_capacity(end - start);
        for i in start..end {
            let time = (i as f32 - width as f32) / src as f32;
            weights.push(std::array::from_fn(|j| {
                tap((time - (phase + j) as f32 / dst as f32) * base as f32)
            }));
        }
        filters.push((start, weights));
    }

    let n = input.len();
    let integer_ratio = N == 1 && (src == 1 || dst == 1);
    const LANES: usize = 8;
    let padding = 2 * width + src * if integer_ratio { LANES } else { 1 };
    input.reserve_exact(padding);
    input.resize(n + padding, [0.; 2]);
    input.copy_within(..n, width);
    input[..width].fill([0.; 2]);
    let mut output = vec![[0.; 2]; count];
    if integer_ratio {
        // For integer ratios every phase uses the full filter. Vectorize
        // over consecutive input blocks instead of padding the phase count.
        for (block, chunk) in output.chunks_mut(LANES * dst).enumerate() {
            let start = block * LANES * src;
            for (phase, (_, weights)) in filters.iter().take(chunk.len()).enumerate() {
                let mut sums = [[0_f32; 2]; LANES];
                for (i, w) in weights.iter().enumerate() {
                    let samples = &input[start + i..][..(LANES - 1) * src + 1];
                    for (j, sum) in sums.iter_mut().enumerate() {
                        // Unit stride lets LLVM load several stereo frames at once.
                        let [l, r] = if src == 1 {
                            samples[j]
                        } else {
                            samples[j * src]
                        };
                        *sum = [l.mul_add(w[0], sum[0]), r.mul_add(w[0], sum[1])];
                    }
                }
                for (out, sum) in chunk[phase..].iter_mut().step_by(dst).zip(sums) {
                    *out = sum;
                }
            }
        }
        return output;
    }
    let edge = tap(6.);
    for (block, chunk) in output.chunks_mut(dst).enumerate() {
        let samples = &input[block * src..block * src + src + 2 * width];
        // Clamping leaves a tiny constant tail on each side. Share the
        // prefix and skip the suffix only below half an ulp of the sum.
        let peak = if dst <= N {
            [0; 2] // All taps are already covered by one group.
        } else {
            // Unsigned comparison of nonnegative finite floats vectorizes.
            samples.iter().fold([0_u32; 2], |[a, b], &[l, r]| {
                [a.max(l.abs().to_bits()), b.max(r.abs().to_bits())]
            })
        };
        let limit = peak.map(|x| {
            if x == 0 {
                return 0.;
            }
            // Even a product that underflows can change the sign of a zero.
            (f32::from_bits(x) * (edge.abs() * (1 << 26) as f32)).max(f32::MIN_POSITIVE)
        });
        let mut prefix = [0.; 2];
        let mut left = 0;
        for (frames, &(start, ref weights)) in chunk.chunks_mut(N).zip(&filters) {
            for &[l, r] in &samples[left..start] {
                prefix = [l.mul_add(edge, prefix[0]), r.mul_add(edge, prefix[1])];
            }
            left = start;
            let end = start + weights.len();
            let mut lsum = [prefix[0]; N];
            let mut rsum = [prefix[1]; N];
            for (&[l, r], w) in samples[start..end].iter().zip(weights) {
                for j in 0..N {
                    lsum[j] = l.mul_add(w[j], lsum[j]);
                    rsum[j] = r.mul_add(w[j], rsum[j]);
                }
            }
            for (j, out) in frames.iter_mut().enumerate() {
                let mut sum = [lsum[j], rsum[j]];
                if sum[0].abs() < limit[0] || sum[1].abs() < limit[1] {
                    for &[l, r] in &samples[end..] {
                        sum = [l.mul_add(edge, sum[0]), r.mul_add(edge, sum[1])];
                    }
                }
                *out = sum;
            }
        }
    }
    output
}
