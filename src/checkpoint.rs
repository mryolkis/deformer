use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use repugnant_pickle::{SequenceType as Seq, Value as V, ops::PickleOp};
use sha2::{Digest, Sha256};

use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use crate::{Message, STEMS};

pub const MODELS: [(&str, &str, &str); 4] = [
    (
        "s",
        "deformer_s.pt",
        "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718",
    ),
    (
        "m",
        "deformer_m.pt",
        "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae",
    ),
    (
        "paper",
        "deformer_paper.pt",
        "817259d48fdd71925e966dde29cfc5a0f018b7733fe054d60080de37d0ad8b81",
    ),
    (
        "paper-adv",
        "deformer_paper_adv.pt",
        "5e7c18ff9bf9c1b5e515fb752f804f79cd1b717744fa0323ab06a58f7609ae98",
    ),
];

pub fn official(ckpt: &Path) -> Option<(&'static str, &'static str)> {
    MODELS
        .iter()
        .find(|(id, _, _)| ckpt == Path::new(id))
        .map(|&(_, name, hash)| (name, hash))
}

pub fn resolve(ckpt: &Path, mut report: impl FnMut(Message) -> Result<()>) -> Result<PathBuf> {
    let Some((name, hash)) = official(ckpt) else {
        ensure!(
            ckpt.is_file(),
            "Checkpoint not found: {}. Use s, m, paper, paper-adv or a local .pt file.",
            ckpt.display()
        );
        return Ok(ckpt.into());
    };
    let dir = Path::new("models");
    let path = dir.join(name);
    let mut sha = Sha256::new();
    if path.exists() {
        report(Message::new(
            format!("Verifying {name}"),
            format!("Проверка {name}"),
        ))?;
        // Avoid thousands of small reads on shared filesystems such as /mnt/c.
        let mut reader = BufReader::with_capacity(256 * 1024, File::open(&path)?);
        std::io::copy(&mut reader, &mut sha)?;
        ensure!(
            format!("{:x}", sha.finalize()) == hash,
            Message::new(
                format!(
                    "Invalid SHA-256 for {}. Move it out of the cache and retry.",
                    path.display()
                ),
                format!(
                    "Не совпадает SHA-256 файла {}. Переместите его из кэша и повторите попытку.",
                    path.display()
                )
            )
        );
    } else {
        fs::create_dir_all(dir)?;
        report(Message::new(
            format!("Downloading {name}"),
            format!("Скачивание {name}"),
        ))?;
        let url = format!(
            "https://huggingface.co/facebook/DeFormer/resolve/5e8783ca563f997dc697bc10c0241a1e42d63ee7/{name}"
        );
        let mut reader = ureq::get(url).call()?.into_body().into_reader();
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        let mut buf = vec![0; 256 * 1024];
        let mut size = 0;
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            let prev = size;
            size += n;
            ensure!(size <= 650_000_000, "Unexpected file size for {name}");
            if size >> 22 != prev >> 22 {
                let mib = size >> 20;
                report(Message::new(
                    format!("Downloading {name} · {mib} MiB"),
                    format!("Скачивание {name} · {mib} МиБ"),
                ))?;
            }
            sha.update(&buf[..n]);
            tmp.write_all(&buf[..n])?;
        }
        ensure!(
            format!("{:x}", sha.finalize()) == hash,
            "SHA-256 mismatch for {name}"
        );
        tmp.persist_noclobber(&path)?;
    }
    Ok(path)
}

pub struct Config {
    pub dims: Vec<usize>,
    pub width: usize,
    pub layers: usize,
    pub segment: usize,
    pub fft: usize,
    pub hop: usize,
}
impl Config {
    pub fn frames(&self) -> usize {
        let hops = self.segment / self.hop + 1;
        hops + usize::from(hops.is_multiple_of(2)) + 1
    }
}
fn pair<'a>(item: &'a V<'a>) -> Result<(&'a str, &'a V<'a>)> {
    if let V::Seq(Seq::Tuple, entry) = item
        && let [V::String(k), v] = entry.as_slice()
    {
        return Ok((*k, v));
    }
    bail!("Expected a key/value pair")
}
fn items<'a>(dict: &'a V<'a>) -> Result<&'a [V<'a>]> {
    if let V::Seq(Seq::Dict, groups) = dict
        && let [V::Seq(Seq::Tuple, entries)] = groups.as_slice()
    {
        return Ok(entries);
    }
    bail!("Expected a DeFormer dictionary")
}
fn field<'a>(dict: &'a V<'a>, key: &str) -> Result<&'a V<'a>> {
    for item in items(dict)? {
        let (k, v) = pair(item)?;
        if k == key {
            return Ok(v);
        }
    }
    bail!("Missing checkpoint field {key}")
}
fn number(v: &V) -> Result<usize> {
    match v {
        V::Int(n) if *n > 0 => Ok(*n as usize),
        _ => bail!("Expected a positive integer"),
    }
}
fn config<'a>(cfg: &'a V<'a>) -> Result<Config> {
    let list = |k| match field(cfg, k)? {
        V::Seq(Seq::List, l) => Ok(l.as_slice()),
        _ => bail!("Invalid list {k}"),
    };
    let int = |k| number(field(cfg, k)?);
    ensure!(
        list("sources")? == STEMS.map(V::String)
            && int("audio_channels")? == 2
            && int("sample_rate")? == 44100,
        "Expected 12 stereo stems at 44100 Hz"
    );
    ensure!(
        list("band_strides")? == [1, 4, 16].map(V::Int)
            && list("band_kernels")? == [3, 4, 16].map(V::Int)
            && list("band_depths")? == [3, 2, 1].map(V::Int)
            && list("band_compress")?
                .iter()
                .all(|n| matches!(n, V::Int(4) | V::Float(4.0)))
            && list("band_compress")?.len() == 3
            && int("conv_kernel")? == 3
            && matches!(field(cfg, "mlp_ratio")?, V::Float(4.0) | V::Int(4))
            && list("band_ratios")? == [0.175, 0.392, 0.433].map(V::Float),
        "Unsupported band configuration"
    );
    let dims = list("dims")?
        .iter()
        .map(number)
        .collect::<Result<Vec<_>>>()?;
    let (width, layers) = (int("slot_width")?, int("n_demix_layers")?);
    let (segment, fft, hop) = (int("segment_samples")?, int("nfft")?, int("hop_size")?);
    // Keep launch dimensions and buffer products bounded for every supported architecture.
    ensure!(
        matches!(
            (dims.as_slice(), width, layers, segment, fft, hop),
            ([4, 256, 512], 512, 6, 176400, 4096, 1024)
                | ([4, 256, 768], 768, 12, 176400, 4096, 1024)
                | ([4, 240, 480, 960], 896, 6, 176400, 4096, 1024)
                | ([4, 8, 16], 16, 1, 1024, 256, 64)
        ),
        "Unsupported DeFormer architecture"
    );
    Ok(Config {
        dims,
        width,
        layers,
        segment,
        fft,
        hop,
    })
}

// Only interpret tensor metadata. No Python globals are imported or executed.
fn storage<'a>(v: &'a V<'a>) -> Result<(&'a str, usize)> {
    let V::Global(fun, args) = v else {
        bail!("Expected tensor")
    };
    ensure!(
        matches!(fun.as_ref(),V::Raw(op) if **op==PickleOp::GLOBAL("torch._utils","_rebuild_tensor_v2")),
        "Unknown tensor entry"
    );
    let [V::Seq(Seq::Tuple, meta)] = args.as_slice() else {
        bail!("Bad tensor metadata")
    };
    let [
        V::PersId(id),
        V::Int(0),
        V::Seq(Seq::Tuple, shape),
        V::Seq(Seq::Tuple, stride),
        ..,
    ] = meta.as_slice()
    else {
        bail!("Expected unoffset tensor")
    };
    let V::Seq(Seq::Tuple, storage) = id.as_ref() else {
        bail!("Bad storage")
    };
    let [V::String("storage"), V::Raw(op), V::String(key), _, size] = storage.as_slice() else {
        bail!("Bad storage key")
    };
    ensure!(
        **op == PickleOp::GLOBAL("torch", "FloatStorage")
            && key.bytes().all(|c| c.is_ascii_digit()),
        "Expected FP32 storage"
    );
    ensure!(
        shape.len() == stride.len() && (1..=4).contains(&shape.len()),
        "Invalid tensor rank"
    );
    let mut n = 1usize;
    for (d, s) in shape.iter().zip(stride).rev() {
        ensure!(number(s)? == n, "Expected a contiguous tensor");
        n = n.checked_mul(number(d)?).context("Dimension overflow")?;
    }
    ensure!(n <= 32_000_000 && n == number(size)?, "Invalid tensor size");
    Ok((key, n))
}

pub enum Tensor {
    Bf16(Vec<bf16>),
    Fp32(Vec<f32>),
}
type Weight = (String, Tensor);

// Convert directly from little-endian checkpoint bytes to the precision
// used on the GPU. Only one weight and a reusable read buffer live on the CPU.
fn read_tensor<T>(
    reader: &mut impl Read,
    buf: &mut [[u8; 4]],
    n: usize,
    convert: impl Fn(f32) -> T,
) -> Result<Vec<T>> {
    let mut data = Vec::with_capacity(n);
    while data.len() < n {
        let count = buf.len().min(n - data.len());
        let chunk = &mut buf[..count];
        reader.read_exact(chunk.as_flattened_mut())?;
        data.extend(chunk.iter().map(|&v| convert(f32::from_le_bytes(v))));
    }
    Ok(data)
}

pub fn load(path: &Path) -> Result<(Config, impl Iterator<Item = Result<Weight>>)> {
    let mut zip = zip::ZipArchive::new(BufReader::new(File::open(path)?))?;
    let pkl = zip
        .file_names()
        .filter_map(|s| s.ok())
        .find(|s| s.ends_with("/data.pkl"))
        .context("Missing data.pkl")?
        .into_owned();
    let mut bytes = vec![];
    zip.by_name(&pkl)?.take(1 << 20).read_to_end(&mut bytes)?;
    let (rem, mut ops) = repugnant_pickle::parse_ops::<nom::error::Error<_>>(&bytes)
        .map_err(|_| anyhow::anyhow!("Invalid pickle metadata"))?;
    ensure!(
        rem.is_empty() && ops.len() < 50000,
        "Invalid checkpoint metadata"
    );
    // Pickle BINFLOAT is big endian. repugnant-pickle 0.0.1 reads it as LE.
    for op in &mut ops {
        if let PickleOp::BINFLOAT(f) = op {
            *f = f64::from_be_bytes(f.to_le_bytes());
        }
    }
    let (values, _) = repugnant_pickle::evaluate(&ops, true)?;
    let root = values.first().context("Empty checkpoint")?;
    ensure!(
        field(root, "format_version")? == &V::Int(1),
        "Expected a DeFormer v1 checkpoint"
    );
    let cfg = config(field(root, "config")?)?;
    let state = items(field(root, "model")?)?;
    let mut entries = Vec::with_capacity(state.len());
    let mut total = 0usize;
    for item in state {
        let (name, v) = pair(item)?;
        let (key, n) = storage(v).with_context(|| format!("Reading {name}"))?;
        total += n;
        ensure!(total <= 160_000_000, "Checkpoint too large");
        entries.push((
            name.to_owned(),
            format!("{}/{key}", pkl.trim_end_matches(".pkl")),
            n,
        ));
    }
    let mut buf = vec![[0u8; 4]; 128 * 1024];
    let weights = entries.into_iter().map(move |(name, entry, n)| {
        let mut reader = zip.by_name(&entry)?;
        ensure!(
            reader.size() == (n * 4) as u64,
            "Bad storage size for {name}"
        );
        let data =
            if !name.contains("norm") && (name.ends_with(".bias") || name.ends_with(".weight")) {
                Tensor::Bf16(read_tensor(&mut reader, &mut buf, n, bf16::from_f32)?)
            } else {
                Tensor::Fp32(read_tensor(&mut reader, &mut buf, n, |v| v)?)
            };
        Ok((name, data))
    });
    Ok((cfg, weights))
}
