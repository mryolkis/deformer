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
fn repeated_windows_keep_their_positions_and_exact_samples() {
    let mut frames = vec![[0.; 2]; 36];
    frames[7][1] = -0.;
    frames[15][1] = -0.;
    frames[35][0] = 0.5;
    let offsets = starts(frames.len(), 4, 0.);
    assert_eq!(
        window_batch(&frames, &offsets, 4, 2),
        (vec![0, 4], vec![0, 1, 0, 1, 0, 0, 0, 0])
    );
    // Do not upload a long run of identical windows just to include its tail.
    assert_eq!(
        window_batch(&frames, &offsets[4..], 4, 2),
        (vec![16], vec![0; 4])
    );
    assert_eq!(window_batch(&frames[..2], &[0], 4, 1), (vec![0], vec![0]));
}

#[test]
fn read_checkpoint_without_cuda() -> Result<()> {
    let mut weights = 0;
    let (cfg, tensors) = checkpoint::load(Path::new("tests/fixtures/tiny.pt"))?;
    for tensor in tensors {
        let (_, values) = tensor?;
        match values {
            checkpoint::Tensor::Bf16(t) => assert!(t.iter().all(|v| v.is_finite())),
            checkpoint::Tensor::Fp32(t) => assert!(t.iter().all(|v| v.is_finite())),
        }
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

fn hash_floats(values: &[f32]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for x in values {
        hash.update(x.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

#[test]
fn periodic_hann_matches_pytorch() {
    let w = hann(176400);
    assert_eq!(w.len(), 176400);
    assert_eq!(
        hash_floats(&w),
        "07ca383cd549df7bee2c936a98a87ce57b111761264cad2cd33635f2dbc6ea1b"
    );
    assert_eq!(
        hash_floats(&hann(1024)),
        "6691a9dc5c2d2406d5ce2212a5663c38589ec704e5002fd492990b4b3c64da2d"
    );
    for (i, &v) in w.iter().enumerate() {
        let angle = std::f64::consts::TAU * i as f64 / 176400.;
        assert!((v as f64 - (0.5 - 0.5 * angle.cos()).max(0.01)).abs() < 4e-7);
    }
}

#[test]
fn resampling_matches_torchaudio() -> Result<()> {
    // 200123 * 147 / 160 rounds down to an integer before torch.ceil.
    let rounded = audio::resample(vec![[0.; 2]; 200123], 48000, RATE);
    assert_eq!(rounded.len(), 183863);
    let (input, rate) = audio::read(Path::new("tests/fixtures/mix.wav"))?;
    let model = audio::resample(input, rate, RATE);
    assert_eq!(model.len(), 2036);
    assert_eq!(
        hash_floats(model.as_flattened()),
        "6a88b59f073deac11c5da7eb945fbcc9a6bbaca3c04e57e9d5dc7ded56b503fe"
    );
    let output = audio::resample(model, RATE, rate);
    assert_eq!(
        hash_floats(output.as_flattened()),
        "3ffa2abf6c23dc233bdb29246e64ddd71f61a778b72bf8eb3ab530ce17e1cd28"
    );
    // Impulses expose the small nonzero coefficients beyond the main lobe.
    let mut impulses = vec![[0.; 2]; 2000];
    impulses[0][0] = 1.;
    impulses[1999][1] = -1.;
    assert_eq!(
        hash_floats(audio::resample(impulses, 32000, RATE).as_flattened()),
        "ec3fd95158e1b4e461494e0f09bc5da680ea71077383fe8d168c925dc73edf0c"
    );
    // A final negative tail tap underflows to -0 in the first channel.
    let mut quiet = vec![[0.; 2]; 500];
    quiet[166][0] = -1e-30;
    let first = audio::resample(quiet, 48000, RATE)[0];
    assert_eq!(first.map(f32::to_bits), [(-0_f32).to_bits(), 0]);
    // Both integer ratios end with an incomplete group of eight frames.
    let frames: Stereo = (0..1115)
        .map(|i| [((i % 37) - 18) as f32 / 64., ((i % 53) - 26) as f32 / 32.])
        .collect();
    assert_eq!(
        hash_floats(audio::resample(frames.clone(), 22050, RATE).as_flattened()),
        "aee21f42e08863ba8b16780017f70fa75a62a3214659539e4eb9332404eed459"
    );
    assert_eq!(
        hash_floats(audio::resample(frames, RATE, 22050).as_flattened()),
        "f5008a75dee93aa2089c2ee690e222820e82937a3700ec42046f0b32625d6bd1"
    );
    Ok(())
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
    check_pytorch_reference(
        "s",
        "940dad0dc02848ce28f1e9f7ed69be25f2a40cd9fbb4a23284dce9a0e53309cb",
        "abfbbbf1d1f7b3d709d40618675e36e3517f94fe8ce18e782e8e12e611adc299",
    )
}

#[test]
#[ignore = "requires CUDA and official DeFormer-M weights"]
fn exact_m_reference() -> Result<()> {
    check_pytorch_reference(
        "m",
        "7a0fb68c30d12b23cad6ac03ceb3ef2a0985450f9d2cee8af80ead3c2a48eaf0",
        "536e10fa4539e30b6782718de43f73dc4efe8a30fccadb8287fb49b4b86ab973",
    )
}

// Original deformer.Separator, PyTorch 2.5.1+cu121, batch size 1, RTX 4070.
fn check_pytorch_reference(model: &str, expected: &str, resampled: &str) -> Result<()> {
    let out = tempfile::tempdir()?;
    let mut job = Job::parse_from([
        "deformer",
        "tests/fixtures/s.wav",
        "tests/fixtures/mix.wav",
        "--ckpt",
        &format!("models/deformer_{model}.pt"),
    ]);
    job.out = out.path().into();
    job.run(&AtomicBool::new(false), |_| {})?;
    assert_eq!(sample_hash(&out.path().join("s"), 44100, 176400)?, expected);
    assert_eq!(
        sample_hash(&out.path().join("mix"), 48000, 2215)?,
        resampled
    );
    // Two distinct windows and one repeat. Exercise both ends of the mask,
    // a partial decoder batch and a different slot order against the full run.
    let (tone, _) = audio::read(&job.inputs[0])?;
    let (short, rate) = audio::read(&job.inputs[1])?;
    let mut middle = audio::resample(short, rate, RATE);
    let len = middle.len();
    middle.resize(tone.len(), [0.; 2]);
    let track = out.path().join("selected.wav");
    audio::write(
        &track,
        &[&tone[..], &middle, &tone].concat(),
        RATE,
        Format::Wav,
        false,
    )?;
    job.inputs = vec![track];
    job.overlap = 0.;
    job.stems = ["strings", "vocals", "drums"].map(String::from).to_vec();
    job.run(&AtomicBool::new(false), |_| {})?;
    for stem in &job.stems {
        let read = |dir| audio::read(&job.out.join(format!("{dir}/{stem}.wav"))).map(|p| p.0);
        let selected = read("selected")?;
        let n = tone.len();
        assert_eq!(selected.len(), 3 * n);
        let hash = hash_floats(read("s")?.as_flattened());
        assert_eq!(hash_floats(selected[..n].as_flattened()), hash, "{stem}");
        assert_eq!(
            hash_floats(selected[2 * n..].as_flattened()),
            hash,
            "{stem}"
        );
        let short = audio::resample(selected[n..n + len].to_vec(), RATE, rate);
        let expected = read("mix")?;
        assert_eq!(
            hash_floats(short[..expected.len()].as_flattened()),
            hash_floats(expected.as_flattened()),
            "{stem}"
        );
    }
    Ok(())
}

// These hashes come from the original Rust CUDA backend on an RTX 4070.
#[test]
#[ignore = "requires CUDA and official Paper and Paper-Adv weights"]
fn exact_cuda_references() -> Result<()> {
    for (model, expected) in [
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
    assert_eq!(
        sample_hash(&out.path().join("mix"), 48000, 2215)?,
        sample_hash(Path::new("tests/fixtures/cuda"), 48000, 2215)?
    );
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
    // At 50% overlap this loop alternates two windows before a distinct
    // tail. Batch 1 computes each window, larger batches can reuse both.
    let repeated = out.path().join("loop.wav");
    let mut cycle = samples[..1024].repeat(5);
    cycle.truncate(cycle.len() - 13);
    audio::write(&repeated, &cycle, RATE, Format::Wav, false)?;
    job.inputs = vec![input, repeated];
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
        for (dir, sr, len) in [("long", 48000, samples.len()), ("loop", RATE, cycle.len())] {
            for stem in &job.stems {
                let file = format!("{dir}/{stem}.wav");
                let path = job.out.join(&file);
                let wav = hound::WavReader::open(&path)?;
                assert_eq!(wav.spec().sample_rate, sr);
                assert_eq!(wav.duration() as usize, len);
                if batch > 1 {
                    assert!(
                        std::fs::read(path)? == std::fs::read(out.path().join("1").join(&file))?,
                        "Batch {batch} changed {file}"
                    );
                }
            }
        }
    }
    Ok(())
}
