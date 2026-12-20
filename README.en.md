# DeFormer for Rust

[Русская версия](README.md) · [Download for Windows or Linux](https://github.com/mryolkis/deformer/releases)

Separate a song into 12 instrument stems or export one stereo mix of your selection. This is an unofficial Rust implementation of [Meta DeFormer](https://github.com/facebookresearch/DeFormer). Audio stays on your computer.

## Get started

1. Download the Windows x86-64 ZIP or Linux x86-64 tar.gz from [Releases](https://github.com/mryolkis/deformer/releases) and extract it to a writable folder.
2. Launch **deformer-gui.exe** on Windows or **deformer-gui** on Linux. Use **English** or **Русский** in the top right to change the language. Switching keeps your files and settings in place.
3. Drop your audio into the window or click **Choose files**. Start with **DeFormer-S**. The first run downloads the selected model unless you open a local checkpoint with **File…**.
4. Choose **Separate stems** to save one file per selected instrument, then click **Separate track**. For an instrumental mix, choose **Mix**, deselect **Vocals** and click **Save mix**.
5. Click **Open output folder** when processing finishes. Each input has its own folder under `separated` by default. Mix mode writes just `mix.wav` or `mix.flac` for each input.

The app starts in Russian on a Russian-language system and in English elsewhere. It remembers your choice in `%LOCALAPPDATA%\DeFormer\language` on Windows or `$XDG_CONFIG_HOME/DeFormer/language` (usually `~/.config/DeFormer/language`) on Linux. Native file dialog buttons follow the operating system language.

## Requirements and downloads

Use an NVIDIA GPU with compute capability 8.0 or higher and a compatible driver. The GUI on Linux requires X11 or Wayland, OpenGL and a working desktop portal for file dialogs. On Ubuntu with X11, install `libxkbcommon-x11-0` if it is missing.

The app checks CUDA on startup and downloads missing runtime libraries automatically. A fresh setup uses about 1.3 GB of network traffic and up to 3 GB of disk space before the model weights. **Stop** interrupts setup. **Retry setup** reuses installed components. Python, PyTorch, FFmpeg and the CUDA Toolkit are unnecessary. Once the libraries and weights are in place, the app works offline.

The [official weights](https://huggingface.co/facebook/DeFormer) are downloaded to `models` in the working directory. DeFormer-S is about 184 MB, M about 610 MB, and Paper and Paper + Adv about 623 MB each. Built-in models and downloaded CUDA archives are checked against pinned SHA-256 hashes.

## Audio and GPU memory

The app reads mono or stereo WAV, FLAC, MP3, Ogg Vorbis and M4A with AAC. Output is stereo at the original sample rate. Recordings at 44.1 kHz retain every frame. For other rates, torchaudio’s float32 length rounding can trim a few frames from long tracks. Use 32-bit float WAV to preserve peaks above 0 dBFS. The 24-bit FLAC export clips values outside the PCM range.

All four official models use 4-second windows at 44.1 kHz. With the default 50% overlap, four windows cover up to 10 seconds of audio. **Advanced → Windows per batch** sets a limit of 1–16 windows. The default is 4. The app lowers the limit based on available GPU memory before processing each file. Within a batch, the network processes bit-identical windows once and reuses their outputs in the original overlap-add order.

If memory is tight, set the batch size to **1**. On an RTX 4070, a 10-second test with all 12 stems peaked at 1,211 MiB for S and 1,819 MiB for M at batch size 1. With four windows those peaks rose to 4,063 and 5,919 MiB. Results vary by hardware and workload. See the [benchmark report in Russian](BENCHMARK.md) for measurements and the limits of bitwise comparisons with PyTorch.

On the test RTX 4070, DeFormer-M matched the original PyTorch 2.5.1+cu121 separator bit for bit across 108 WAV files from nine inputs (54,677,592 float32 samples). Three inputs also matched PyTorch 2.6.0+cu124 with its version of cuFFT. Use the same cuFFT version for both runs. A different cuFFT can change the input spectrum. The [reference tests](tests/fixtures/README.md) cover all 12 outputs of S and M at 44.1 and 48 kHz.

## Command line

Use `./deformer` on Linux or `.\deformer.exe` in Windows PowerShell.

```sh
# Separate all stems
./deformer song.wav

# Make an instrumental mix using DeFormer-M
./deformer song.flac --ckpt m --mix --exclude vocals

# Save drums and bass separately with a smaller memory footprint
./deformer song.mp3 --stems drums,bass --batch-size 1 --format flac

# Use a local model for multiple files
./deformer first.wav second.wav --ckpt models/deformer_s.pt -o tracks

./deformer --help
```

Built-in model names are `s`, `m`, `paper` and `paper-adv`. The stem identifiers and output filenames are the same in both languages.

```text
drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx, strings
```

## Build and test

Use stable Rust and a C/C++ toolchain. On Windows, install the Visual Studio C++ Build Tools and use MSVC. On Ubuntu, install `build-essential pkg-config libxkbcommon-dev libxkbcommon-x11-0 libwayland-dev libgl1-mesa-dev libx11-dev nasm`.

```sh
cargo build --locked --release --bins
cargo test --locked --release --all-targets
```

The binaries are in `target/release`. Building and running the default tests requires no GPU. For a CLI-only build, use `cargo build --locked --release --no-default-features --bin deformer`. The [CUDA tests](https://github.com/mryolkis/deformer/blob/main/tests/fixtures/README.md) require a compatible GPU and, for the full suite, the four official checkpoints.

## License

This adaptation and the official weights are released under [CC BY-NC 4.0](LICENSE) for noncommercial use with attribution. See [NOTICE](NOTICE) for credits, changes and third-party terms.
