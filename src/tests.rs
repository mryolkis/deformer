use super::*;
use std::path::Path;

fn example(out: &Path) -> Job {
    let mut job = Job::parse_from([
        "deformer",
        "--ckpt",
        "tests/fixtures/tiny.pt",
        "tests/fixtures/mix.wav",
        "--stems",
        "vocals,strings",
        "--batch-size",
        "2",
    ]);
    job.out = out.into();
    job
}

#[test]
fn window_starts_cover_short_exact_and_unaligned_tails() {
    assert_eq!(starts(7, 8, 0.5), [0]);
    assert_eq!(starts(8, 8, 0.), [0]);
    assert_eq!(starts(16, 8, 0.), [0, 8]);
    assert_eq!(starts(17, 8, 0.5), [0, 4, 8, 9]);
    assert_eq!(starts(13, 8, 0.75), [0, 2, 4, 5]);
    // At 44.1 kHz each official window spans four seconds. The final
    // window ends exactly on the last frame, even one frame past a batch.
    let job = Job::parse_from(["deformer", "song.wav"]);
    assert_eq!(job.batch_size, DEFAULT_BATCH_SIZE);
    assert_eq!(
        starts(10 * RATE as usize + 1, 176400, job.overlap),
        [0, 88200, 176400, 264600, 264601]
    );
}

#[test]
fn read_checkpoint_without_cuda() -> Result<()> {
    let mut weights = 0;
    let (cfg, tensors) = checkpoint::load(Path::new("tests/fixtures/tiny.pt"))?;
    for tensor in tensors {
        let (_, values) = tensor?;
        assert!(values.iter().all(|v| v.is_finite()));
        weights += 1;
    }
    assert_eq!(cfg.dims, [4, 8, 16]);
    assert_eq!(
        (cfg.frames(), cfg.width, cfg.layers, weights),
        (18, 16, 1, 275)
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn selected_stems_with_overlap_resampling_and_partial_batch() -> Result<()> {
    let out = tempfile::tempdir()?;
    let job = example(out.path());
    let mut progress = 0.;
    job.run(&AtomicBool::new(false), |p| {
        assert!((progress..=1.).contains(&p.fraction));
        progress = p.fraction;
    })?;
    assert_eq!(progress, 1.);
    for stem in &job.stems {
        let (actual, rate) = audio::read(&out.path().join(format!("mix/{stem}.wav")))?;
        assert_eq!(rate, 48000);
        assert_eq!(actual.len(), 2215);
        assert!(actual.iter().flatten().all(|v| v.is_finite()));
        assert!(actual.iter().flatten().any(|v| v.abs() > 0.01));
    }
    assert_eq!(out.path().join("mix").read_dir()?.count(), 2);
    assert!(job.run(&AtomicBool::new(false), |_| {}).is_err());
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn mix_matches_sum_of_selected_stems_only() -> Result<()> {
    let out = tempfile::tempdir()?;
    let mut job = example(out.path());
    job.run(&AtomicBool::new(false), |_| {})?;
    let separate = out.path().join("mix");
    job.out = out.path().join("combined");
    job.mix = true;
    job.run(&AtomicBool::new(false), |_| {})?;
    let folder = job.out.join("mix");
    assert_eq!(folder.read_dir()?.count(), 1);
    let (mix, sr) = audio::read(&folder.join("mix.wav"))?;
    let (a, _) = audio::read(&separate.join("vocals.wav"))?;
    let (b, _) = audio::read(&separate.join("strings.wav"))?;
    assert_eq!((sr, mix.len()), (48000, 2215));
    for ((x, y), z) in mix
        .iter()
        .flatten()
        .zip(a.iter().flatten())
        .zip(b.iter().flatten())
    {
        assert!((x - y - z).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn exclude_vocals_keeps_other_eleven_stems() {
    let mut job = Job::parse_from(["deformer", "song.wav", "--mix", "--exclude", "vocals"]);
    assert!(job.mix);
    let ids = job.selected().unwrap();
    assert_eq!(ids.len(), 11);
    assert!(!ids.contains(&2));
    job.exclude = STEMS.map(String::from).to_vec();
    assert!(job.selected().is_err());
    assert!(
        Job::try_parse_from([
            "deformer",
            "song.wav",
            "--stems",
            "bass",
            "--exclude",
            "vocals"
        ])
        .is_err()
    );
}

#[test]
#[ignore = "requires CUDA"]
fn mono_and_short_input_returns_twelve_stereo_flacs() -> Result<()> {
    let out = tempfile::tempdir()?;
    let path = out.path().join("Моно.wav");
    let mut wav = hound::WavWriter::create(
        &path,
        hound::WavSpec {
            channels: 1,
            sample_rate: 44100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for n in 0..400 {
        wav.write_sample(n as i16)?;
    }
    wav.finalize()?;
    let mut job = example(out.path());
    job.stems.clear();
    job.inputs = vec![path];
    job.format = Format::Flac;
    job.run(&AtomicBool::new(false), |_| {})?;
    for stem in STEMS {
        let (frames, rate) = audio::read(&out.path().join(format!("Моно/{stem}.flac")))?;
        assert_eq!(frames.len(), 400);
        assert_eq!(rate, 44100);
    }
    Ok(())
}

#[test]
fn rejects_bad_settings_before_loading_weights() {
    let mut job = example(Path::new("separated"));
    for overlap in [f64::NAN, -0.01, 1.] {
        job.overlap = overlap;
        assert!(job.selected().is_err());
    }
    job.overlap = 0.5;
    job.batch_size = 0;
    assert!(job.selected().is_err());
    job.batch_size = MAX_BATCH_SIZE + 1;
    assert!(job.selected().is_err());
    job.batch_size = MAX_BATCH_SIZE;
    assert!(job.selected().is_ok());
    job.batch_size = 1;
    job.stems = vec!["unknown".into()];
    assert!(job.selected().is_err());
    job.stems = vec!["bass".into(), "bass".into()];
    assert!(job.selected().is_err());
    job.stems.clear();
    job.inputs.push(job.inputs[0].clone());
    assert!(
        job.run(&AtomicBool::new(false), |_| {})
            .unwrap_err()
            .to_string()
            .contains("Duplicate output")
    );
}

#[test]
fn cancellation_does_not_write_output() -> Result<()> {
    let out = tempfile::tempdir()?;
    let job = example(out.path());
    let cancel = AtomicBool::new(false);
    let result = job.run(&cancel, |_| cancel.store(true, Ordering::Relaxed));
    assert_eq!(result.unwrap_err().to_string(), "Cancelled");
    assert_eq!(out.path().read_dir()?.count(), 0);
    Ok(())
}

#[test]
fn periodic_hann_table_matches_window() {
    let w = hann(176400);
    assert_eq!(w.len(), 176400);
    for (i, &v) in w.iter().enumerate() {
        let angle = std::f64::consts::TAU * i as f64 / 176400.;
        assert!((v as f64 - (0.5 - 0.5 * angle.cos()).max(0.01)).abs() < 4e-7);
    }
}

// Hash interleaved little-endian float32 samples in slot order. WAV tags are excluded.
fn sample_hash(dir: &Path, rate: u32, frames: u32) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for stem in STEMS {
        let mut wav = hound::WavReader::open(dir.join(format!("{stem}.wav")))?;
        assert_eq!(
            (wav.spec().channels, wav.spec().sample_rate, wav.duration()),
            (2, rate, frames)
        );
        for x in wav.samples::<f32>() {
            hash.update(x?.to_le_bytes());
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

#[test]
#[ignore = "requires CUDA and official DeFormer-S weights"]
fn exact_s_reference() -> Result<()> {
    let out = tempfile::tempdir()?;
    let mut job = Job::parse_from([
        "deformer",
        "tests/fixtures/s.wav",
        "--ckpt",
        "models/deformer_s.pt",
    ]);
    job.out = out.path().into();
    job.run(&AtomicBool::new(false), |_| {})?;
    assert_eq!(
        sample_hash(&out.path().join("s"), 44100, 176400)?,
        "940dad0dc02848ce28f1e9f7ed69be25f2a40cd9fbb4a23284dce9a0e53309cb"
    );
    // A partial decoder batch still pads the overlapping band to 12 slots.
    // Check both the padding and a different slot order against the full run.
    job.stems = vec!["vocals".into(), "drums".into()];
    job.out = out.path().join("selected");
    job.run(&AtomicBool::new(false), |_| {})?;
    for stem in &job.stems {
        let file = format!("s/{stem}.wav");
        assert!(
            std::fs::read(job.out.join(&file))? == std::fs::read(out.path().join(&file))?,
            "Selected {stem} differs from the full decode"
        );
    }
    Ok(())
}

// These hashes come from the original Rust CUDA backend on an RTX 4070.
#[test]
#[ignore = "requires CUDA and official M, Paper and Paper-Adv weights"]
fn exact_cuda_references() -> Result<()> {
    for (model, expected) in [
        (
            "m",
            "06941b32ca1713566ea5d229fd76208f5cb51726c8cd11f6a200f95d734e8a4f",
        ),
        (
            "paper",
            "f075ba137805661b1dcd749572d7d1d1120dff849f4a874ddf1ec56ad6f2e95f",
        ),
        (
            "paper_adv",
            "e83baca68f469e5665f244cad90356459363b17d78530542513ba7536a0a4758",
        ),
    ] {
        let out = tempfile::tempdir()?;
        let mut job = Job::parse_from([
            "deformer",
            "tests/fixtures/s.wav",
            "--ckpt",
            &format!("models/deformer_{model}.pt"),
        ]);
        job.out = out.path().into();
        job.run(&AtomicBool::new(false), |_| {})?;
        assert_eq!(
            sample_hash(&out.path().join("s"), 44100, 176400)?,
            expected,
            "{model}"
        );
        if model == "paper" {
            // The six-row tail of Paper's frequency attention must end at each
            // window. A following window of silence must leave the first intact.
            let (mut pair, rate) = audio::read(&job.inputs[0])?;
            pair.resize(2 * pair.len(), [0.; 2]);
            job.inputs[0] = out.path().join("pair.wav");
            audio::write(&job.inputs[0], &pair, rate, Format::Wav, false)?;
            job.overlap = 0.;
            job.batch_size = 2;
            job.stems = vec!["vocals".into()];
            job.run(&AtomicBool::new(false), |_| {})?;
            let (single, _) = audio::read(&job.out.join("s/vocals.wav"))?;
            let (both, _) = audio::read(&job.out.join("pair/vocals.wav"))?;
            assert_eq!(both.len(), pair.len());
            assert!(
                single
                    .iter()
                    .flatten()
                    .zip(both.iter().flatten())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn exact_tiny_cuda_reference() -> Result<()> {
    let out = tempfile::tempdir()?;
    let mut job = example(out.path());
    job.stems.clear();
    job.run(&AtomicBool::new(false), |_| {})?;
    // Only the 1024-sample test window uses the host's cosf. Keep the
    // pre-optimization reference for each OS, including its rounding.
    let expected = if cfg!(target_os = "linux") {
        "412ad401b61f1bd8769cef23db2ff7f64585c1d1bf90f3e02e5126ecb01fb407"
    } else {
        "0d043f23f2f9f15c6b5cdfd4a091eb8673ba1fb8ac2a907993e08c9347f85e02"
    };
    assert_eq!(sample_hash(&out.path().join("mix"), 48000, 2215)?, expected);
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn batched_windows_match_serial_with_overlap_and_resampling() -> Result<()> {
    let out = tempfile::tempdir()?;
    let mut job = example(out.path());
    // Twenty distinct windows at the model rate, with an unaligned final hop.
    // Five selected stems also cross the decoder's twelve-row boundary.
    let input = out.path().join("long.wav");
    let samples = (0..11371)
        .map(|i| [(i % 37) as f32 / 64., (i % 53) as f32 / -64.])
        .collect::<Stereo>();
    audio::write(&input, &samples, 48000, Format::Wav, false)?;
    job.inputs = vec![input];
    job.stems = ["strings", "vocals", "bass", "wind", "drums"]
        .map(String::from)
        .to_vec();
    for batch in [1, DEFAULT_BATCH_SIZE, MAX_BATCH_SIZE] {
        job.batch_size = batch;
        job.out = out.path().join(batch.to_string());
        let mut progress = 0.;
        job.run(&AtomicBool::new(false), |p| {
            assert!((progress..=1.).contains(&p.fraction));
            progress = p.fraction;
        })?;
        assert_eq!(progress, 1.);
        for stem in &job.stems {
            let file = format!("long/{stem}.wav");
            let path = job.out.join(&file);
            let wav = hound::WavReader::open(&path)?;
            assert_eq!(wav.spec().sample_rate, 48000);
            assert_eq!(wav.duration() as usize, samples.len());
            if batch > 1 {
                assert!(
                    std::fs::read(path)? == std::fs::read(out.path().join("1").join(file))?,
                    "Batch {batch} changed {stem}"
                );
            }
        }
    }
    Ok(())
}
