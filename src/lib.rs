mod audio;
mod checkpoint;
mod cuda;
pub use cuda::prepare_cuda;
mod model;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, ensure};
use audio::{Stereo, hann};
pub use checkpoint::MODELS;
use clap::{Parser, ValueEnum};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

pub const STEMS: [&str; 12] = [
    "drums",
    "bass",
    "vocals",
    "piano",
    "ac_guitar",
    "e_guitar",
    "wind",
    "pitched_perc",
    "keys",
    "sitar",
    "sfx",
    "strings",
];
const RATE: u32 = 44100;
pub const DEFAULT_BATCH_SIZE: usize = 4;
pub const MAX_BATCH_SIZE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Format {
    Wav,
    Flac,
}

impl Format {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
        }
    }
}

#[derive(Clone, Debug, Parser)]
#[command(
    version,
    about = "Separate music into 12 instrument stems with DeFormer"
)]
pub struct Job {
    /// Input audio files
    #[arg(required = true)]
    pub inputs: Vec<PathBuf>,
    /// Local .pt file or official model (s, m, paper, paper-adv). Models are cached in ./models
    #[arg(long, default_value = "s")]
    pub ckpt: PathBuf,
    /// Parent folder for per-song results
    #[arg(short, long, default_value = "separated")]
    pub out: PathBuf,
    /// Comma-separated output stems (default: all)
    #[arg(long,value_delimiter=',',value_parser=clap::builder::PossibleValuesParser::new(STEMS))]
    pub stems: Vec<String>,
    /// Omit these stems from the full set, e.g. --mix --exclude vocals
    #[arg(long, value_delimiter=',', conflicts_with="stems", value_parser=clap::builder::PossibleValuesParser::new(STEMS))]
    pub exclude: Vec<String>,
    /// Write one stereo mix of the selected stems per input file
    #[arg(long)]
    pub mix: bool,
    /// Fraction shared by adjacent windows, in [0,1)
    #[arg(long, default_value_t = 0.5)]
    pub overlap: f64,
    /// Maximum windows per network batch (1-16). Reduced to fit available VRAM
    #[arg(long, default_value_t = DEFAULT_BATCH_SIZE)]
    pub batch_size: usize,
    /// 32-bit float WAV or 24-bit PCM FLAC
    #[arg(long,value_enum,default_value_t=Format::Wav)]
    pub format: Format,
    /// Replace existing output files
    #[arg(long)]
    pub overwrite: bool,
}

// The GUI can change language while a worker is sending progress. Paths,
// counters and other language-independent messages only need one string.
#[derive(Debug, Default)]
pub struct Message {
    pub english: String,
    pub russian: Option<String>,
}

impl Message {
    pub fn new(english: impl Into<String>, russian: impl Into<String>) -> Self {
        Self {
            english: english.into(),
            russian: Some(russian.into()),
        }
    }
}

impl From<String> for Message {
    fn from(english: String) -> Self {
        Self {
            english,
            russian: None,
        }
    }
}

impl std::fmt::Display for Message {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.english.fmt(f)
    }
}

pub struct Progress {
    pub message: Message,
    pub fraction: f32,
}

fn starts(n: usize, segment: usize, overlap: f64) -> Vec<usize> {
    let last = n.saturating_sub(segment);
    let step = ((segment as f64 * (1. - overlap)).round_ties_even() as usize).max(1);
    let mut offsets: Vec<_> = (0..=last).step_by(step).collect();
    if offsets.last() != Some(&last) {
        offsets.push(last);
    }
    offsets
}

// Run the network once for identical windows (e.g. loops or silence).
// The indices replay their results in the original overlap-add order.
fn window_batch(
    audio: &[[f32; 2]],
    offsets: &[usize],
    segment: usize,
    limit: usize,
) -> (Vec<usize>, Vec<usize>) {
    let len = segment.min(audio.len());
    let samples = |start: usize| audio[start..start + len].as_flattened();
    let mut unique = Vec::with_capacity(limit);
    let mut indices = Vec::with_capacity(limit);
    for &start in offsets {
        let window = samples(start);
        if let Some(i) = unique.iter().position(|&s| {
            samples(s)
                .iter()
                .zip(window)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        }) {
            indices.push(i);
        } else {
            // stft transfers a contiguous range. Bound it even after a long loop.
            if unique.len() == limit || start - offsets[0] > (limit - 1) * segment {
                break;
            }
            indices.push(unique.len());
            unique.push(start);
        }
    }
    (unique, indices)
}

impl Job {
    fn selected(&self) -> Result<Vec<usize>> {
        ensure!(!self.inputs.is_empty(), "Choose at least one audio file");
        ensure!(!self.out.as_os_str().is_empty(), "Choose an output folder");
        ensure!(
            (0.0..1.0).contains(&self.overlap),
            "Overlap must be in [0,1)"
        );
        ensure!(
            (1..=MAX_BATCH_SIZE).contains(&self.batch_size),
            "Batch size must be between 1 and {MAX_BATCH_SIZE}"
        );
        ensure!(
            self.stems.is_empty() || self.exclude.is_empty(),
            "Choose either --stems or --exclude"
        );
        let names = if self.stems.is_empty() {
            &self.exclude
        } else {
            &self.stems
        };
        let mut ids = Vec::new();
        for stem in names {
            let id = STEMS
                .iter()
                .position(|&s| s == stem)
                .with_context(|| format!("Unknown stem {stem}"))?;
            ensure!(!ids.contains(&id), "Duplicate stem {stem}");
            ids.push(id);
        }
        if self.stems.is_empty() {
            ids = (0..STEMS.len()).filter(|id| !ids.contains(id)).collect();
        }
        ensure!(!ids.is_empty(), "Select at least one stem");
        Ok(ids)
    }

    pub fn run(&self, cancel: &AtomicBool, mut report: impl FnMut(Progress)) -> Result<()> {
        let ids = self.selected()?;
        let outputs = if self.mix {
            vec!["mix"]
        } else {
            ids.iter().map(|&id| STEMS[id]).collect()
        };
        let mut dirs = HashSet::new();
        let mut paths = Vec::new();
        for input in &self.inputs {
            ensure!(input.is_file(), "File not found: {}", input.display());
            let dir = self
                .out
                .join(input.file_stem().context("Missing file name")?);
            ensure!(
                dirs.insert(dir.to_string_lossy().to_lowercase()),
                "Duplicate output folder: {}",
                dir.display()
            );
            let mut files = Vec::new();
            for name in &outputs {
                let file = dir.join(format!("{name}.{}", self.format.extension()));
                ensure!(
                    self.overwrite || !file.exists(),
                    "{} exists. Choose another folder or enable overwrite.",
                    file.display()
                );
                if file.exists() {
                    let target = file.canonicalize()?;
                    ensure!(
                        !self
                            .inputs
                            .iter()
                            .any(|p| p.canonicalize().ok().as_ref() == Some(&target)),
                        "Output would replace an input"
                    );
                }
                files.push(file);
            }
            paths.push((dir, files));
        }

        let check = || {
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            Ok(())
        };
        check()?;
        prepare_cuda(cancel, &mut report)?;
        let model = model::Gpu::load(&self.ckpt, |message| {
            report(Progress {
                message,
                fraction: 0.,
            });
            check()
        })?;
        let seg = model.cfg.segment;
        let window = hann(seg);

        for (index, (input, (dir, files))) in self.inputs.iter().zip(paths).enumerate() {
            check()?;
            std::fs::create_dir_all(&dir)?;
            let (audio, sr) =
                audio::read(input).with_context(|| format!("Reading {}", input.display()))?;
            let n_in = audio.len();
            let audio = audio::resample(audio, sr, RATE);
            let n = audio.len();
            let offsets = starts(n, seg, self.overlap);
            let mut norm = vec![0.; n];
            let mut sums: Vec<Stereo> = vec![vec![[0.; 2]; n]; outputs.len()];
            let total = self.inputs.len();
            let batch_size = model.batch_size(self.batch_size.min(offsets.len()))?;
            let mut done = 0;
            while done < offsets.len() {
                check()?;
                let (batch, indices) = window_batch(&audio, &offsets[done..], seg, batch_size);
                let chunk = &offsets[done..done + indices.len()];
                let range = if chunk.len() == 1 {
                    (done + 1).to_string()
                } else {
                    format!("{}–{}", done + 1, done + chunk.len())
                };
                let message = format!(
                    "[{}/{}] {} · CUDA · {range}/{}",
                    index + 1,
                    total,
                    input.file_name().unwrap().to_string_lossy(),
                    offsets.len()
                );
                let mut progress = |fraction: f32| {
                    report(Progress {
                        message: message.clone().into(),
                        fraction: (index as f32
                            + (done as f32 + fraction * chunk.len() as f32) / offsets.len() as f32)
                            / total as f32,
                    })
                };
                progress(0.);
                let spec = model.stft(&audio, &batch)?;
                let results = model.forward(spec, &ids, &check, progress)?;
                check()?;
                let frames = model.istft(results)?;
                // Accumulate in the original window and stem order, including for a mix.
                let stride = seg * ids.len();
                for (&start, i) in chunk.iter().zip(indices) {
                    check()?;
                    let stems = &frames[i * stride..(i + 1) * stride];
                    for (i, stem) in stems.chunks_exact(seg).enumerate() {
                        let acc = &mut sums[if self.mix { 0 } else { i }];
                        for ((out, sample), &w) in acc[start..].iter_mut().zip(stem).zip(&window) {
                            out[0] += w * sample[0];
                            out[1] += w * sample[1];
                        }
                    }
                    for (dst, w) in norm[start..].iter_mut().zip(&window) {
                        *dst += w;
                    }
                }
                done += chunk.len();
            }
            for (mut stem, file) in sums.into_iter().zip(files) {
                check()?;
                for (frame, &w) in stem.iter_mut().zip(&norm) {
                    frame[0] /= w;
                    frame[1] /= w;
                }
                let mut stem = audio::resample(stem, RATE, sr);
                stem.truncate(n_in);
                audio::write(&file, &stem, sr, self.format, self.overwrite)
                    .with_context(|| format!("Writing {}", file.display()))?;
            }
            report(Progress {
                message: format!("{} -> {}", input.display(), dir.display()).into(),
                fraction: (index + 1) as f32 / total as f32,
            });
        }
        Ok(())
    }
}
