# StreamVC
A from-scratch implementation of Google's StreamVC: Real-Time Low-Latency Voice Conversion

This repository implements StreamVC ([Yang et al., 2024](https://arxiv.org/abs/2401.03078),
[samples](https://google-research.github.io/seanet/stream_vc/)) with PyTorch Lightning: a
streaming voice converter that keeps what is said and how it is said (content, intonation) and
replaces the voice with the one of a short target recording. Every network is causal and runs
in 20 ms chunks. The architectural latency is 60 ms, as in the paper.

## How it works

![StreamVC architecture (A) and training (B)](docs/img/streamvc_overview.svg)

The figure shows the paper model (`architecture: v1`). StreamVC-v2 (below) keeps the same
data flow, inputs, pseudo-labels and latency and swaps the networks.

- **Content encoder (paper 2.2.1, 2.3.1):** trained to predict HuBERT pseudo-labels: features
  of HuBERT-Base layer 7, clustered with mini-batch k-means into 100 units. The last activation
  before the LayerNorm and the projection is the content latent passed to the decoder, with
  the gradient from the decoder stopped.
- **Speaker encoder (2.2.2):** per-frame SoundStream encoder, aggregated with learnable pooling
  (attention weights from one learnable query).
- **f0 and energy (2.2.3):** Yin with thresholds 0.05, 0.1 and 0.15. Each gives the f0, the
  cumulative mean normalized difference at the chosen period and the unvoiced flag (9 values),
  plus the energy of the frame. The f0 is whitened (log f0, mean and std of the utterance
  during training, running statistics while streaming), so the decoder learns the intonation
  but not the source speaker's pitch range.
- **Decoder (2.2.4):** SoundStream decoder with FiLM layers between the residual units.
- **Training (2.3.2):** adversarial (MelGAN multi-scale waveform + SoundStream STFT
  discriminators, hinge loss), feature-matching and multi-scale mel reconstruction losses with
  the SoundStream weights (1, 100, 1), plus cross-entropy for the pseudo-labels.
- **Latency (2.4.2):** output frame t is trained against input frame t-2 (2-frame lookahead),
  and the Yin window spans 3 frames. Every convolution is causal, so the converter needs input
  up to 60 ms ahead of what it outputs, and nothing more.

`tests/test_model.py` checks that streaming in chunks of 20 ms or 60 ms gives the same output
as one offline pass (max. difference < 1e-5), and that changing future input never changes
past output.

### StreamVC-v2 (`configs/streamvc_v2.yaml`)

An optional, faster generator with a current GAN-vocoder recipe, selected with
`model.architecture: v2`. Everything outside the networks is unchanged: 16 kHz, 20 ms frames,
HuBERT pseudo-labels (the same k-means file), Yin f0 / energy, the losses and their weights,
the 2-frame lookahead and the 60 ms architectural latency.

| Part           | v1 (paper)                                  | v2                                                                     |
| -------------- | ------------------------------------------- | ---------------------------------------------------------------------- |
| Encoders       | SoundStream, residual units at 16 kHz       | strided stem to 200 Hz / 50 Hz + causal ConvNeXt blocks                |
| Speaker pool   | attention, 1 query                          | attention, 4 queries                                                   |
| Decoder        | SoundStream + FiLM, waveform at 16 kHz      | causal ConvNeXt + FiLM at 50 / 200 Hz, predicts an STFT (n_fft 320, hop 80), causal iSTFT (Vocos-style) |
| Parameters     | 31.0M                                       | 16.2M                                                                  |
| Discriminators | MelGAN waveform + SoundStream STFT          | HiFi-GAN multi-period + multi-resolution spectrogram                   |
| Optimizer      | Adam 1e-4, betas (0.5, 0.9), constant       | AdamW 2e-4, betas (0.8, 0.99), weight decay 0.01, warm-up + cosine     |

The iSTFT overlap-add (15 ms) is part of the 40 ms lookahead, not added to it: output sample n
only depends on frames up to n, and the decoder learns to place the overlap inside the
lookahead budget. The streaming == offline and causality tests run for both architectures.

Measured with the same benchmark as the table under *Conversion* (random weights, the speed does
not depend on them):

| Device         | Chunk | v1 p95 / latency      | v2 p95 / latency      |
| -------------- | ----- | --------------------- | --------------------- |
| CUDA           | 20 ms | 17.1 ms / 77 ms       | 14.3 ms / 74 ms       |
| CPU, 8 threads | 20 ms | 36.0 ms / not real time | 16.5 ms / 77 ms     |
| CPU, 1 thread  | 20 ms | 35.0 ms / not real time | 16.1 ms / 76 ms     |
| CPU offline    | -     | RTF 0.21              | RTF 0.012             |

Training memory (bf16): v2 peaks at 4.9 GB reserved with batch 8 x 1.28 s (v1: 5.2 GB). The
quality of v2 has not been measured against v1 yet (that needs full training runs); a short
run trains stably. A v2 checkpoint cannot be resumed as v1 or the other way round.

**Why AdamW?** The paper inherits SoundStream's Adam. AdamW with `weight_decay: 0` is the same
update, so the paper configs keep `optimizer: adam`. With weight decay, AdamW decouples it from
the adaptive step (Adam's L2 penalty is rescaled per parameter); v2 decays only weight matrices
and convolution kernels, not biases, norms, layer scales, weight-norm gains or FiLM layers.
Switching the optimizer of an existing run changes the optimizer state layout, so start a new
run (or resume with the same `optimizer`).

### Licensing

| Part                                        | License         | Notes                                                      |
| ------------------------------------------- | --------------- | ---------------------------------------------------------- |
| This code                                   | MIT (`LICENSE`) | written from scratch from the paper                        |
| Converter checkpoint                        | your choice     | contains only weights trained here, no third-party weights |
| HuBERT-Base (`facebook/hubert-base-ls960`)  | Apache-2.0      | teacher for the pseudo-labels, used only during training   |
| XLS-R 300M (`facebook/wav2vec2-xls-r-300m`) | Apache-2.0      | optional multilingual teacher                              |
| Training data                               | per dataset     | e.g. LibriTTS(-R) CC-BY-4.0, Common Voice CC0              |

The previous SoundStorm version needed the Mimi codec (CC-BY-4.0) at inference time and Kyutai
TTS. StreamVC needs no pretrained model at inference time: the teacher only produces training
labels and is not stored in checkpoints. Avoid non-commercial teachers such as mHuBERT-147
(CC-BY-NC-SA-4.0) if the converter should be usable commercially.

## Setup

```bash
uv venv --python 3.14 .venv
# Pick the CUDA index that matches your driver (cu134 shown here).
uv pip install --python .venv/Scripts/python.exe torch==2.15.0 --index-url https://download.pytorch.org/whl/cu134
uv pip install --python .venv/Scripts/python.exe -r requirements.txt   # includes sounddevice
```

The HuBERT teacher is downloaded from Hugging Face on the first training run. torchaudio is
not used anywhere.

## Training

Point `data.train_dir` / `data.val_dir` at folders of audio files (`.wav` / `.flac` / `.ogg` /
`.mp3`, any sample rate, mono or stereo; one speaker per file). Both configs list the
LibriTTS folders under `data/LibriTTS/` (train-clean-100/360, train-other-500, dev-clean).
Then run:

```bash
python train.py fit -c configs/streamvc_small.yaml   # paper model, batch fitted to a 6 GB GPU
python train.py fit -c configs/streamvc_paper.yaml   # paper settings (batch 128, LibriTTS)
```

Finding the files is cached per folder in `.soundstorm_index.tsv` (headers and directory
mtimes): later runs stat only the directories and list only those that changed, so the 33k files
of LibriTTS-R train-clean-100 are indexed in 0.15 s instead of 25 s. Folders in `train_dir` are
scanned in parallel. A file overwritten in place under the same name is not noticed; set
`data.use_index_cache: false` once (or delete the file) after such edits.

Before the first step, `prepare_data` fits the k-means centroids (`model.kmeans_path`) on random
training files. `python train.py cache -c <config>` does only that plus the audio index, without
training. Any value can be overridden on the command line, for example
`--data.train_dir=/path/to/wavs` or `--model.teacher_name=facebook/wav2vec2-xls-r-300m`.

Notes:

- **Steps:** the GAN uses manual optimization, and Lightning counts the generator and the
  discriminator step separately. One batch = 2 steps once the discriminator runs
  (`model.disc_start` batches of reconstruction-only warm-up count 1 step each). The paper's
  1.3M training steps are `max_steps: 2600000`. `max_steps`, checkpoint names and the Runs
  list use these steps; the `step` column of `metrics.csv` (the chart's x axis) counts batches.
- **Memory:** activations take about 0.34 GB per second of audio in a batch with
  `bf16-mixed` (0.59 GB in fp32). `streamvc_small.yaml` uses 8 x 1.28 s in bf16 (about 5 GB).
  The web UI shows an estimate for the config in the editor.
- **Japanese / other languages:** HuBERT-Base was trained on English only. For other languages
  try `teacher_name: facebook/wav2vec2-xls-r-300m` with a middle layer (e.g. 12) and its own
  `kmeans_path`. Changing the teacher requires a new k-means file and a new training run.
- **Values not in the paper** (segment length, reference length, learning rate, gradient
  clipping, warm-up, the cross-entropy weight) are config options, marked in
  `configs/streamvc_paper.yaml`.

### Interrupting and resuming

- `last.ckpt` is refreshed every `every_n_train_steps`.
- **Ctrl+C** saves `checkpoints/interrupted.ckpt` before exiting (`utils/callbacks.py`).
- Resume with the same config:

```bash
python train.py fit -c configs/streamvc_small.yaml \
    --ckpt_path lightning_logs/version_0/checkpoints/interrupted.ckpt   # or last.ckpt
```

## Conversion

```bash
# streaming: 20 ms chunks exactly like a live stream; prints RTF and latency
python convert.py --ckpt lightning_logs/version_0/checkpoints/last.ckpt \
    --source speech.wav --reference target_speaker.wav --output outputs/converted.wav \
    --mode streaming --chunk_frames 1 --device cpu --threads 1
# offline: one pass with utterance-level f0 statistics
python convert.py ... --mode offline
# export only the converter (31M parameters, no discriminators / optimizer state)
python convert.py --ckpt last.ckpt --export streamvc_generator.pt
```

The reported end-to-end latency follows the paper: architectural latency (60 ms) + buffering
of a chunk + the 95th-percentile compute time of one chunk. The paper measured 10.8 ms per
chunk on one Pixel 7 core with XNNPACK (70.8 ms in total).

Measured with the paper-size model (31M parameters, about 370M multiply-adds per 20 ms) in
PyTorch eager mode, RTX 3060 Laptop / 16-thread laptop CPU:

| Device         | Chunk | Compute per chunk (p95) | Real time      | End-to-end latency |
| -------------- | ----- | ----------------------- | -------------- | ------------------ |
| CUDA           | 20 ms | 17.6 ms                 | yes (RTF 0.89) | 78 ms              |
| CUDA           | 40 ms | 17.5 ms                 | yes (RTF 0.44) | 98 ms              |
| CPU, 8 threads | 20 ms | 30.8 ms                 | no             | -                  |
| CPU, 8 threads | 40 ms | 36.9 ms                 | yes (RTF 0.84) | 117 ms             |
| CPU, 1 thread  | 60 ms | 52.8 ms                 | yes (RTF 0.86) | 153 ms             |

On the GPU the time per chunk is dominated by kernel launches (it hardly grows with the
chunk). On the CPU, PyTorch's per-call overhead on 20 ms inputs is what keeps the smallest
chunk above real time; offline conversion runs at RTF 0.4 on the same CPU.

### Live microphone conversion

```bash
python realtime.py --list-devices
python realtime.py --ckpt last.ckpt --reference target_speaker.wav --chunk_frames 2 --device cpu
python realtime.py ... --input 1 --output 3 --passthrough   # pick devices / check them without converting
```

`realtime.py` and the web UI's **Live conversion** card share `utils/live.py`: the sound card runs
at its own rate (e.g. 48 kHz), a chunked sinc resampler converts to and from 16 kHz, and a
worker thread converts one chunk at a time so the audio callback never waits for the model.
Late chunks are dropped instead of piling up latency, and the status reports compute time,
RTF, end-to-end latency (model + chunk + compute + resampler + device buffers), dropouts and
levels. Use headphones: the microphone would otherwise pick up the converted voice.

## Web UI

![alt text](docs/img/ui_train.png)

```bash
python web_ui/server.py            # opens http://127.0.0.1:7860
python web_ui/server.py --ckpt lightning_logs/version_0/checkpoints/last.ckpt --port 8000 --no-browser
```

The server uses only the Python standard library (`http.server`) plus the project's code. The
page is plain HTML, CSS and JavaScript.

- **Convert tab:** load a checkpoint, record or drop the source speech and the target voice, and
  convert in **Streaming** mode (chunked, with the chunk size of your choice, measures latency
  and RTF per chunk) or **Offline** mode. Results are saved to `outputs/web_ui/<id>/`.
- **Live conversion:** pick the input / output devices of the machine running the server and
  convert the microphone to the target voice in real time (chunk size from the streaming
  options), with levels, latency and dropouts updated every 0.5 s. Converting files and
  starting training stop a running live session.
- **Paper demo samples:** with **Use the demo samples of the paper**, a LibriTTS source and a
  VCTK target of the [demo page](https://google-research.github.io/seanet/stream_vc/) are
  downloaded on first use (cached in `outputs/google_stream_vc/`) and loaded as inputs, and
  Google's StreamVC output for the same pair plays next to ours for comparison.
- **Train tab:** open a config from `configs/`, edit the YAML in place, validate it with the
  real LightningCLI, save it, and start or stop `train.py fit`. The console output and the
  curves (mel reconstruction loss and pseudo-label accuracy from `metrics.csv`) update live.
  **Prepare data only** runs `train.py cache` (audio index + k-means). **Interrupt** works like
  Ctrl+C. To continue, pick the run under **Runs** and press **Resume**. Each run keeps its
  config, logs and checkpoints in `outputs/train_runs/<id>/`.
- **Datasets tab:** resumable, verified downloads of LibriTTS-R, Libri-Light, Common Voice and
  others (`utils/downloader`).
- **Language:** English or 日本語 (`web_ui/static/translations/<lang>.json`).

## Rust app (`stream_vc/`)

A native app that runs trained models without Python: a CLI and a desktop GUI (egui) for live
microphone conversion and file conversion. The inference code is a port of the PyTorch model
(both architectures, the Yin features and the resampler); `cargo test` checks it against Python
outputs (max. difference 1.3e-5).

```bash
# 1. export the generator (weight norm folded, fp32, config in the metadata)
python convert.py --ckpt lightning_logs/version_0/checkpoints/last.ckpt --export_safetensors model.safetensors

# 2. build and run (Rust 1.85+)
cd stream_vc
cargo run --release -- devices
cargo run --release -- convert --model ../model.safetensors \
    --source speech.wav --reference target_speaker.wav --output converted.wav --mode streaming --chunk-frames 1
cargo run --release -- live --model ../model.safetensors --reference target_speaker.wav --chunk-frames 2
cargo run --release -- ../model.safetensors voice_a.wav voice_b.wav   # GUI (no subcommand; arguments optional)
```

- One binary, `stream_vc/target/release/stream-vc(.exe)`: started without a subcommand (or by
  double-click) it opens the GUI; `stream-vc convert|live|devices ...` is the CLI with the
  options of `convert.py` / `realtime.py`.
- `core/` (`stream_vc_core`): model, Yin, resampler, WAV I/O, live audio (cpal).
- `gui/` (`stream_vc_gui`, builds `stream-vc`): the CLI (`cli.rs`) and the macOS-style window (traffic-light title bar, sidebar, cards).
  Load the target voices in advance (**Add voices…**, several WAV files at once, or drop them on
  the window); each one's speaker embedding is computed once. Pick the input / output devices
  and press **Start**: the microphone is converted to the selected voice and played on the
  output device. Clicking another voice switches the target while live, without restarting or
  a gap; **Pass-through** can be toggled live too (device check). Levels, compute time, RTF,
  latency and dropouts update continuously. The **Convert file** page converts WAV files like
  `convert.py`.
- Audio files: WAV only (any PCM / float format, mixed to mono).
- CPU timing of the Rust CLI (12.8 s LibriTTS utterance): v2 20 ms chunks p95 10.1 ms (70 ms
  end-to-end latency), offline RTF 0.036; v1 needs 40 ms chunks (p95 29.9 ms, 110 ms).
- Fixtures for the parity tests: `python stream_vc/tools/make_fixtures.py`.
- Existing checkpoints / exported `.pt` files, several at once, verified against PyTorch:
  `python stream_vc/tools/pt_to_safetensors.py last.ckpt gen.pt --out-dir exported/`
  (`-o file.safetensors` for one input, `--force` to overwrite, `--no-verify` to skip the check).

## Layout

```
train.py                 LightningCLI entry point (fit / cache)
convert.py               command-line conversion (streaming or offline), generator export
realtime.py              live microphone -> speaker conversion (sounddevice)
web_ui/                  browser UI: server.py, trainer_process.py, static/ (html, css, js, translations)
configs/                 YAML configs
stream_vc/               Rust app: core/ (inference, CLI), gui/ (egui desktop app)
models/                  streaming.py (causal / streamable convs), streamvc.py (generator),
                         streamvc_v2.py (ConvNeXt encoders, iSTFT decoder),
                         pitch.py (Yin f0 + energy), discriminators.py, losses.py,
                         lightning_module.py
dataloaders/             index.py (audio header cache), dataset.py, datamodule.py
utils/                   audio.py (soundfile I/O), resample.py (sinc resampler),
                         teacher.py (HuBERT labels + k-means), inference.py, callbacks.py,
                         downloader/
tests/                   pytest: streaming == offline, causality, Yin, data pipeline
```
