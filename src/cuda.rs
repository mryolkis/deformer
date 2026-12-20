//! Shared first-run setup for the CLI and the graphical application.
mod packages;

use crate::{Message, Progress};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{result, sys::CUdevice_attribute};
use packages::PACKAGES;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

struct Package<'a> {
    name: &'static str,
    url: &'static str,
    sha: &'a str,
    size: u64,
    files: &'static [&'static str],
}

fn cache_dir() -> Result<PathBuf> {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(target_os = "linux")]
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")));
    Ok(base
        .filter(|p| p.is_absolute())
        .context("Cannot locate the user cache")?
        .join("DeFormer")
        .join("cuda-12.1.1-cudnn-9.1"))
}

fn local_name(file: &str) -> &str {
    // cudarc checks the unsuffixed name before cuFFT 12 from CUDA 13.
    if file == "cufft64_11.dll" {
        "cufft.dll"
    } else {
        file
    }
}

fn present(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
}

#[cfg(windows)]
fn available(dir: &Path, file: &str) -> bool {
    let has_file = |d: &Path| {
        present(&d.join(local_name(file))) || (file != local_name(file) && present(&d.join(file)))
    };
    has_file(dir)
        || std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(has_file))
            .unwrap_or(false)
        || std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .any(|p| p.is_absolute() && has_file(&p))
}

#[cfg(target_os = "linux")]
fn available(dir: &Path, file: &str) -> bool {
    // Probe the same SONAMEs that the runtime uses for system installations.
    present(&dir.join(file)) || unsafe { libloading::Library::new(file).is_ok() }
}

#[cfg(windows)]
fn activate(dir: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW;
    if dir.is_dir() {
        let path: Vec<_> = dir.as_os_str().encode_wide().chain([0]).collect();
        // The UTF-16 buffer lives through the call. Only this process is affected.
        if unsafe { SetDllDirectoryW(path.as_ptr()) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn activate(dir: &Path) -> Result<()> {
    // dlopen uses the initial search path. Keep the cached SONAMEs resident so
    // cudarc and cuDNN can resolve them without restarting the application.
    static LIBS: OnceLock<Vec<libloading::Library>> = OnceLock::new();
    let mut libs = Vec::new();
    for file in PACKAGES.iter().flat_map(|p| p.files) {
        let path = dir.join(file);
        if path.is_file() {
            libs.push(
                unsafe { libloading::Library::new(&path) }
                    .with_context(|| format!("Loading {}", path.display()))?,
            );
        }
    }
    LIBS.get_or_init(|| libs);
    Ok(())
}

fn check(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    Ok(())
}

impl Package<'_> {
    fn missing(&self, dir: &Path) -> bool {
        self.files.iter().any(|file| !available(dir, file))
    }

    fn fetch(&self, dir: &Path, cancel: &AtomicBool, update: impl FnMut(u64)) -> Result<()> {
        let agent = ureq::Agent::config_builder()
            .https_only(true)
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .timeout_per_read(Some(Duration::from_secs(30)))
            .build()
            .new_agent();
        let response = agent.get(self.url).call()?;
        ensure!(
            response.status() == 200,
            "Unexpected HTTP status {}",
            response.status()
        );
        self.install(dir, response.into_body().into_reader(), cancel, update)
    }

    fn install(
        &self,
        dir: &Path,
        mut reader: impl Read,
        cancel: &AtomicBool,
        mut update: impl FnMut(u64),
    ) -> Result<()> {
        let mut archive = tempfile::tempfile_in(dir)?;
        let mut buf = vec![0; 256 * 1024];
        let mut hash = Sha256::new();
        let mut total = 0;
        loop {
            check(cancel)?;
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            let prev = total;
            total += n as u64;
            ensure!(total <= self.size, "Download exceeds expected size");
            hash.update(&buf[..n]);
            archive.write_all(&buf[..n])?;
            if total >> 22 != prev >> 22 {
                update(total);
            }
        }
        check(cancel)?;
        ensure!(
            total == self.size && format!("{:x}", hash.finalize()) == self.sha,
            "Incomplete download or SHA-256 mismatch for {}",
            self.name
        );
        update(total);
        self.extract(dir, archive, cancel)
    }

    fn extract(&self, dir: &Path, archive: File, cancel: &AtomicBool) -> Result<()> {
        let mut zip = zip::ZipArchive::new(BufReader::new(archive))?;
        let mut buf = vec![0; 256 * 1024];
        for &name in self.files {
            check(cancel)?;
            let dest = dir.join(local_name(name));
            if available(dir, name) {
                continue;
            }
            // Never use an archive member's directory or name as a destination path.
            let entry = zip
                .file_names()
                .filter_map(|s| s.ok())
                .find(|p| p.rsplit('/').next() == Some(name))
                .with_context(|| format!("Missing {name} in {}", self.name))?
                .into_owned();
            let mut reader = zip.by_name(&entry)?;
            let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
            loop {
                check(cancel)?;
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                tmp.write_all(&buf[..n])?;
            }
            ensure!(
                reader.size() > 0 && tmp.as_file().metadata()?.len() == reader.size(),
                "Invalid {name}"
            );
            check(cancel)?;
            tmp.persist(&dest)?;
        }
        Ok(())
    }
}

pub fn prepare_cuda(cancel: &AtomicBool, mut report: impl FnMut(Progress)) -> Result<()> {
    static READY: OnceLock<()> = OnceLock::new();
    check(cancel)?;
    if READY.get().is_some() {
        return Ok(());
    }
    report(Progress {
        message: Message::new("Checking CUDA…", "Проверка CUDA…"),
        fraction: 0.,
    });
    check(cancel)?;
    // No runtime download can replace the graphics driver or add BF16 hardware.
    ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        Message::new("Install the NVIDIA driver.", "Установите драйвер NVIDIA")
    );
    // Query the device before downloading. Creating and releasing its primary
    // context here would make the model initialize the same context twice.
    let major = result::init()
        .and_then(|()| result::device::get(0))
        .and_then(|device| unsafe {
            // The driver returned a valid device ordinal in the preceding call.
            result::device::get_attribute(
                device,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            )
        })
        .context(Message::new(
            "Could not access the NVIDIA GPU",
            "Не удалось открыть видеокарту NVIDIA",
        ))?;
    ensure!(
        major >= 8,
        Message::new(
            "BF16 requires an NVIDIA GPU with compute capability 8.0 or higher.",
            "Для BF16 требуется NVIDIA с compute capability от 8.0",
        )
    );
    let dir = cache_dir()?;
    if PACKAGES.iter().any(|pkg| pkg.missing(&dir)) {
        fs::create_dir_all(&dir).with_context(|| format!("Creating {}", dir.display()))?;
        // CLI and GUI can start together. Recheck under the lock before fetching.
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join("install.lock"))?;
        let mut waiting = false;
        loop {
            check(cancel)?;
            match lock.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock) => {
                    if !waiting {
                        report(Progress {
                            message: Message::new(
                                "Another instance is installing CUDA…",
                                "Другое окно устанавливает CUDA…",
                            ),
                            fraction: 0.,
                        });
                        waiting = true;
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
                Err(e) => return Err(e.into()),
            }
        }
        let missing: Vec<_> = PACKAGES.iter().filter(|p| p.missing(&dir)).collect();
        let total = missing.iter().map(|p| p.size).sum::<u64>();
        let mut done = 0;
        for p in missing {
            let mut update = |bytes: u64| {
                let name = p.name;
                let message = if bytes == p.size {
                    Message::new(format!("Installing {name}…"), format!("Установка {name}…"))
                } else {
                    let mib = (done + bytes) >> 20;
                    let total_mib = total.div_ceil(1 << 20);
                    Message::new(
                        format!("Downloading {name} · {mib} / {total_mib} MiB"),
                        format!("Загрузка {name} · {mib} / {total_mib} МиБ"),
                    )
                };
                report(Progress {
                    message,
                    fraction: (done + bytes) as f32 / total as f32,
                });
            };
            update(0);
            check(cancel)?;
            p.fetch(&dir, cancel, update).with_context(|| {
                Message::new(
                    format!("Could not install {}", p.name),
                    format!("Не удалось установить {}", p.name),
                )
            })?;
            done += p.size;
        }
    }
    check(cancel)?;
    activate(&dir)?;
    // cudarc loads libraries lazily. Probe before the first call to avoid a panic.
    unsafe {
        ensure!(
            cudarc::nvrtc::sys::is_culib_present(),
            "CUDA 12 NVRTC not found"
        );
        ensure!(
            cudarc::cublaslt::sys::is_culib_present(),
            "CUDA 12 cuBLASLt not found"
        );
        ensure!(cudarc::cufft::sys::is_culib_present(), "cuFFT 11 not found");
        ensure!(
            cudarc::cudnn::sys::is_culib_present(),
            "cuDNN 9 for CUDA 12 not found"
        );
    }
    READY.get_or_init(|| ());
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use zip::write::SimpleFileOptions;

    fn package(size: usize, sha: &str) -> Package<'_> {
        Package {
            name: "test",
            url: "unused",
            sha,
            size: size as u64,
            files: &["deformer-test-library.bin"],
        }
    }

    fn archive() -> Result<Vec<u8>> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file(
            "bin/deformer-test-library.bin",
            SimpleFileOptions::default(),
        )?;
        zip.write_all(b"library")?;
        zip.start_file("bin/unexpected.exe", SimpleFileOptions::default())?;
        zip.write_all(b"ignored")?;
        Ok(zip.finish()?.into_inner())
    }

    #[test]
    fn installs_only_pinned_files_and_reuses_them() -> Result<()> {
        let d = tempfile::tempdir()?;
        let bytes = archive()?;
        let hash = format!("{:x}", Sha256::digest(&bytes));
        let p = package(bytes.len(), &hash);
        let cancel = AtomicBool::new(false);
        assert!(p.missing(d.path()));
        p.install(d.path(), bytes.as_slice(), &cancel, |_| {})?;
        assert!(!p.missing(d.path()));
        assert_eq!(fs::read(d.path().join(p.files[0]))?, b"library");
        assert_eq!(fs::read_dir(d.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn interrupted_or_corrupt_archive_never_installs() -> Result<()> {
        let d = tempfile::tempdir()?;
        let bytes = archive()?;
        let hash = format!("{:x}", Sha256::digest(&bytes));
        let p = package(bytes.len(), &hash);
        let cancel = AtomicBool::new(false);
        for input in [
            &bytes[1..],
            &vec![0u8; bytes.len()],
            &vec![0u8; bytes.len() + 1],
        ] {
            assert!(p.install(d.path(), input, &cancel, |_| {}).is_err());
        }
        let result = p.install(d.path(), bytes.as_slice(), &cancel, |_| {
            cancel.store(true, Ordering::Relaxed)
        });
        assert_eq!(result.unwrap_err().to_string(), "Cancelled");
        assert_eq!(fs::read_dir(d.path())?.count(), 0);
        Ok(())
    }
}
