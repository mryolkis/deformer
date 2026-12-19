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

// Six-zero-crossing Hann-windowed sinc, with the same rolloff as torchaudio.
// Cache a filter per fractional phase for the common 44.1/48 kHz conversion.
pub fn resample(input: Stereo, from: u32, to: u32) -> Stereo {
    if from == to {
        return input;
    }
    let (mut a, mut b) = (from, to);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let (src, dst) = ((from / a) as usize, (to / a) as usize);
    let scale = 0.99 * (dst as f64 / src as f64).min(1.);
    let width = (6. / scale).ceil() as isize;
    let count = (input.len() * dst).div_ceil(src);
    let filters: Vec<Vec<f32>> = (0..dst.min(count))
        .map(|phase| {
            let frac = ((phase * src) % dst) as f64 / dst as f64;
            (-width..=width)
                .map(|i| {
                    let t = ((i as f64 - frac) * scale).clamp(-6., 6.) * std::f64::consts::PI;
                    let sinc = if t == 0. { 1. } else { t.sin() / t };
                    (scale * sinc * (t / 12.).cos().powi(2)) as f32
                })
                .collect()
        })
        .collect();
    (0..count)
        .map(|i| {
            let start = (i * src / dst) as isize - width;
            let mut frame = [0.; 2];
            for (j, &w) in filters[i % dst].iter().enumerate() {
                if let Some(x) = input.get((start + j as isize) as usize) {
                    frame[0] += w * x[0];
                    frame[1] += w * x[1];
                }
            }
            frame
        })
        .collect()
}
