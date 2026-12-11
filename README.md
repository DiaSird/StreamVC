# StreamVC
A from-scratch implementation of Google's StreamVC: Real-Time Low-Latency Voice Conversion

This repository implements StreamVC ([Yang et al., 2024](https://arxiv.org/abs/2401.03078),
[samples](https://google-research.github.io/seanet/stream_vc/)) with PyTorch Lightning: a
streaming voice converter that keeps what is said and how it is said (content, intonation) and
replaces the voice with the one of a short target recording. Every network is causal and runs
in 20 ms chunks. The architectural latency is 60 ms, as in the paper.

## How it works

![StreamVC architecture (A) and training (B)](docs/img/streamvc_overview.svg)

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

## Layout

```
train.py                 LightningCLI entry point (fit / cache)
convert.py               command-line conversion (streaming or offline), generator export
realtime.py              live microphone -> speaker conversion (sounddevice)
web_ui/                  browser UI: server.py, trainer_process.py, static/ (html, css, js, translations)
configs/                 YAML configs
models/                  streaming.py (causal / streamable convs), streamvc.py (generator),
                         pitch.py (Yin f0 + energy), discriminators.py, losses.py,
                         lightning_module.py
dataloaders/             index.py (audio header cache), dataset.py, datamodule.py
utils/                   audio.py (soundfile I/O), resample.py (sinc resampler),
                         teacher.py (HuBERT labels + k-means), inference.py, callbacks.py,
                         downloader/
tests/                   pytest: streaming == offline, causality, Yin, data pipeline
```
