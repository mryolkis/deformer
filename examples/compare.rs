//! Compare the actual float32 samples. WAV headers may differ between writers.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use hound::{SampleFormat, WavReader};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

#[derive(Parser)]
struct Args {
    reference: PathBuf,
    candidate: PathBuf,
}

fn wav_names(dir: &Path) -> Result<Vec<OsString>> {
    let mut names = Vec::new();
    for entry in dir.read_dir().with_context(|| dir.display().to_string())? {
        let entry = entry?;
        if entry.file_type()?.is_file()
            && entry
                .path()
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        {
            names.push(entry.file_name());
        }
    }
    names.sort();
    ensure!(!names.is_empty(), "No WAV files in {}", dir.display());
    Ok(names)
}

fn compare(reference: &Path, candidate: &Path) -> Result<(u64, u64)> {
    let a = WavReader::open(reference)?;
    let b = WavReader::open(candidate)?;
    ensure!(
        a.spec() == b.spec(),
        "Sample format, rate or channels differ"
    );
    ensure!(
        a.spec().sample_format == SampleFormat::Float && a.spec().bits_per_sample == 32,
        "Expected float32 WAV"
    );
    let count = a.len();
    ensure!(
        count > 0 && count == b.len(),
        "Empty or unequal sample counts"
    );
    let mut different = 0;
    for (x, y) in a.into_samples::<f32>().zip(b.into_samples::<f32>()) {
        let (x, y) = (x?, y?);
        ensure!(x.is_finite() && y.is_finite(), "Non-finite sample");
        different += u64::from(x.to_bits() != y.to_bits());
    }
    Ok((different, u64::from(count)))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let names = wav_names(&args.reference)?;
    ensure!(names == wav_names(&args.candidate)?, "WAV file sets differ");
    let (mut different, mut total) = (0, 0);
    for name in &names {
        let (diff, count) = compare(&args.reference.join(name), &args.candidate.join(name))
            .with_context(|| name.to_string_lossy().into_owned())?;
        println!("{}  {diff}/{count} different", name.to_string_lossy());
        different += diff;
        total += count;
    }
    println!(
        "{} files, {different}/{total} different samples",
        names.len()
    );
    ensure!(different == 0, "Audio differs at the bit level");
    Ok(())
}

#[test]
fn detects_one_bit_and_signed_zero() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let write = |name, samples: [f32; 2]| -> Result<PathBuf> {
        let path = dir.path().join(name);
        let mut wav = hound::WavWriter::create(
            &path,
            hound::WavSpec {
                channels: 2,
                sample_rate: 44100,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            },
        )?;
        for sample in samples {
            wav.write_sample(sample)?;
        }
        wav.finalize()?;
        Ok(path)
    };
    let a = write("a.wav", [0.0, 1.0])?;
    let b = write("b.wav", [-0.0, f32::from_bits(1.0f32.to_bits() + 1)])?;
    assert_eq!(compare(&a, &a)?, (0, 2));
    assert_eq!(compare(&a, &b)?, (2, 2));
    Ok(())
}
