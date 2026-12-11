//! Live conversion: microphone -> StreamVC -> speaker (port of utils/live.py).
//!
//! Sound cards run at their own rate (44.1 / 48 kHz); the stream is resampled
//! to and from the model's 16 kHz with [`StreamResampler`].
//!
//! Threads:
//! * the input callback only queues microphone samples,
//! * a worker thread converts one block at a time,
//! * the output callback plays whatever converted audio is ready (silence and
//!   an "underrun" when the converter falls behind). Audio more than four
//!   blocks behind is dropped to keep the latency bounded.
//!
//! Latency (see [`LiveStatus::latency_ms`]): model latency (60 ms) + one block
//! of buffering + p95 compute time + resampler delays.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::Serialize;

use crate::engine::percentile;
use crate::model::Model;
use crate::pitch::Whitening;
use crate::resample::StreamResampler;

#[derive(Clone, Debug, Serialize)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub rate: u32,
    pub is_default: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct DeviceList {
    pub inputs: Vec<DeviceInfo>,
    pub outputs: Vec<DeviceInfo>,
}

fn device_name(d: &cpal::Device) -> String {
    d.description()
        .map_or_else(|_| "<unknown>".to_owned(), |x| x.name().to_owned())
}

/// Input / output devices of the default host.
pub fn list_devices() -> Result<DeviceList> {
    let host = cpal::default_host();
    let default_in = host.default_input_device().map(|d| device_name(&d));
    let default_out = host.default_output_device().map(|d| device_name(&d));
    let mut list = DeviceList::default();
    for (index, d) in host.input_devices()?.enumerate() {
        let name = device_name(&d);
        let rate = d.default_input_config().map_or(0, |c| c.sample_rate());
        let is_default = default_in.as_deref() == Some(name.as_str());
        list.inputs.push(DeviceInfo {
            index,
            name,
            rate,
            is_default,
        });
    }
    for (index, d) in host.output_devices()?.enumerate() {
        let name = device_name(&d);
        let rate = d.default_output_config().map_or(0, |c| c.sample_rate());
        let is_default = default_out.as_deref() == Some(name.as_str());
        list.outputs.push(DeviceInfo {
            index,
            name,
            rate,
            is_default,
        });
    }
    Ok(list)
}

#[derive(Clone, Debug, Default)]
pub struct LiveConfig {
    /// Device names (None = system default).
    pub input: Option<String>,
    pub output: Option<String>,
    /// Block size in 20 ms frames.
    pub chunk_frames: usize,
    /// Play the microphone unconverted (device check).
    pub passthrough: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LiveStatus {
    pub running: bool,
    pub error: Option<String>,
    pub rate: u32,
    pub input: String,
    pub output: String,
    pub chunk_ms: f32,
    pub blocks: u64,
    pub compute_mean_ms: f32,
    pub compute_p95_ms: f32,
    pub rtf: f32,
    pub underruns: u64,
    pub dropped: u64,
    pub latency_ms: f32,
    /// Peak levels since the previous `status()` call.
    pub in_level: f32,
    pub out_level: f32,
    pub elapsed_s: f32,
    pub passthrough: bool,
}

#[derive(Debug, Default)]
struct Shared {
    outbox: VecDeque<f32>,
    compute_ms: VecDeque<f32>,
    blocks: u64,
    underruns: u64,
    dropped: u64,
    in_level: f32,
    out_level: f32,
    error: Option<String>,
    /// Target voice requested by `set_speaker`, picked up before the next block.
    next_speaker: Option<Vec<f32>>,
}

fn lock(shared: &Mutex<Shared>) -> std::sync::MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

fn find_device(devices: impl Iterator<Item = cpal::Device>, name: &str) -> Option<cpal::Device> {
    devices.into_iter().find(|d| device_name(d) == name)
}

/// One running microphone -> speaker conversion. Dropping it stops it.
pub struct LiveSession {
    _input: cpal::Stream,
    _output: cpal::Stream,
    running: Arc<AtomicBool>,
    passthrough_flag: Arc<AtomicBool>,
    shared: Arc<Mutex<Shared>>,
    worker: Option<JoinHandle<()>>,
    started: Instant,
    rate: u32,
    block: usize,
    names: (String, String),
    model_latency_ms: f32,
    resample_ms: f32,
}

impl std::fmt::Debug for LiveSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveSession")
            .field("rate", &self.rate)
            .field("block", &self.block)
            .finish()
    }
}

impl LiveSession {
    /// Open the devices and start converting with the given speaker embedding.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn start(model: Arc<Model>, speaker: Vec<f32>, config: &LiveConfig) -> Result<Self> {
        let host = cpal::default_host();
        let input = match &config.input {
            Some(name) => find_device(host.input_devices()?, name)
                .with_context(|| format!("input device {name:?} not found"))?,
            None => host
                .default_input_device()
                .context("no default input device")?,
        };
        let output = match &config.output {
            Some(name) => find_device(host.output_devices()?, name)
                .with_context(|| format!("output device {name:?} not found"))?,
            None => host
                .default_output_device()
                .context("no default output device")?,
        };
        let in_cfg = input.default_input_config()?;
        let out_cfg = output.default_output_config()?;
        // One rate for both directions: the output's, if the input supports it.
        let rate = out_cfg.sample_rate();
        let in_rate_ok = input
            .supported_input_configs()?
            .any(|c| c.min_sample_rate() <= rate && rate <= c.max_sample_rate());
        let rate = if in_rate_ok {
            rate
        } else {
            in_cfg.sample_rate()
        };
        if rate != out_cfg.sample_rate()
            && !output
                .supported_output_configs()?
                .any(|c| c.min_sample_rate() <= rate && rate <= c.max_sample_rate())
        {
            bail!("the input and output devices have no sample rate in common");
        }
        let model_sr = model.sample_rate();
        let chunk_frames = config.chunk_frames.max(1);
        let block = ((chunk_frames * model.hop()) as f64 * f64::from(rate) / f64::from(model_sr))
            .round() as usize;
        let in_channels = usize::from(in_cfg.channels().max(1));
        let out_channels = usize::from(out_cfg.channels().max(1));

        let running = Arc::new(AtomicBool::new(true));
        let passthrough_flag = Arc::new(AtomicBool::new(config.passthrough));
        let shared = Arc::new(Mutex::new(Shared::default()));
        // One block of silence so the first conversion has time to run.
        lock(&shared).outbox.extend(std::iter::repeat_n(0.0, block));
        let (tx, rx): (Sender<Vec<f32>>, Receiver<Vec<f32>>) = mpsc::channel();

        let to_model = StreamResampler::new(rate, model_sr);
        let to_device = StreamResampler::new(model_sr, rate);
        let resample_ms = 1000.0
            * (to_model.delay() as f32 / rate as f32 + to_device.delay() as f32 / model_sr as f32);

        // ---- worker
        let worker = {
            let (running, shared, model) = (
                Arc::clone(&running),
                Arc::clone(&shared),
                Arc::clone(&model),
            );
            let passthrough = Arc::clone(&passthrough_flag);
            std::thread::Builder::new()
                .name("stream-vc-worker".into())
                .spawn(move || {
                    let mut stream = model.new_stream(speaker, Whitening::Running);
                    let (mut to_model, mut to_device) = (to_model, to_device);
                    let (mut pending, mut mic) = (Vec::<f32>::new(), Vec::<f32>::new());
                    let hop = model.hop();
                    while running.load(Ordering::Relaxed) {
                        let Ok(samples) = rx.recv() else { break };
                        mic.extend(samples);
                        while mic.len() >= block {
                            let chunk: Vec<f32> = mic.drain(..block).collect();
                            let t = Instant::now();
                            let next_speaker = lock(&shared).next_speaker.take();
                            if let Some(spk) = next_speaker {
                                model.set_speaker(&mut stream, spk);
                            }
                            let out = if passthrough.load(Ordering::Relaxed) {
                                chunk
                            } else {
                                pending.extend(to_model.push(&chunk));
                                let usable = pending.len() / hop * hop;
                                let x: Vec<f32> = pending.drain(..usable).collect();
                                match model.process(&x, &mut stream) {
                                    Ok(y) => to_device.push(&y),
                                    Err(e) => {
                                        lock(&shared).error = Some(format!("{e:#}"));
                                        running.store(false, Ordering::Relaxed);
                                        return;
                                    }
                                }
                            };
                            let ms = t.elapsed().as_secs_f32() * 1000.0;
                            let mut s = lock(&shared);
                            if s.compute_ms.len() >= 500 {
                                s.compute_ms.pop_front();
                            }
                            s.compute_ms.push_back(ms);
                            s.blocks += 1;
                            if s.outbox.len() > 4 * block {
                                s.outbox.clear(); // too far behind: drop old audio
                                s.dropped += 1;
                            }
                            s.outbox.extend(out);
                        }
                    }
                })?
        };

        // ---- devices
        let err_shared = Arc::clone(&shared);
        let on_error = move |e: cpal::Error| {
            let mut s = lock(&err_shared);
            match e.kind() {
                // Glitch reports (e.g. a WASAPI capture discontinuity): the stream keeps
                // running, so count it like a dropped block instead of stopping.
                cpal::ErrorKind::Xrun => s.dropped += 1,
                _ => s.error = Some(e.to_string()),
            }
        };
        let in_shared = Arc::clone(&shared);
        let input_stream = input.build_input_stream::<f32, _, _>(
            cpal::StreamConfig {
                channels: in_cfg.channels(),
                sample_rate: rate,
                buffer_size: cpal::BufferSize::Default,
            },
            move |data: &[f32], _| {
                let mono: Vec<f32> = data
                    .chunks(in_channels)
                    .map(|f| f.iter().sum::<f32>() / f.len() as f32)
                    .collect();
                let peak = mono.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                {
                    let mut s = lock(&in_shared);
                    s.in_level = s.in_level.max(peak);
                }
                let _ = tx.send(mono); // the worker is gone when stopping
            },
            on_error.clone(),
            None,
        )?;
        let out_shared = Arc::clone(&shared);
        let output_stream = output.build_output_stream::<f32, _, _>(
            cpal::StreamConfig {
                channels: out_cfg.channels(),
                sample_rate: rate,
                buffer_size: cpal::BufferSize::Default,
            },
            move |data: &mut [f32], _| {
                let mut s = lock(&out_shared);
                let mut peak = 0.0_f32;
                let mut short = false;
                for frame in data.chunks_mut(out_channels) {
                    let v = s.outbox.pop_front().unwrap_or_else(|| {
                        short = true;
                        0.0
                    });
                    peak = peak.max(v.abs());
                    frame.fill(v);
                }
                if short && s.blocks > 2 {
                    s.underruns += 1;
                }
                s.out_level = s.out_level.max(peak);
            },
            on_error,
            None,
        )?;
        input_stream.play()?;
        output_stream.play()?;

        Ok(Self {
            _input: input_stream,
            _output: output_stream,
            running,
            passthrough_flag,
            shared,
            worker: Some(worker),
            started: Instant::now(),
            rate,
            block,
            names: (device_name(&input), device_name(&output)),
            model_latency_ms: model.latency_ms(),
            resample_ms,
        })
    }

    /// Change the target voice while running (next block, no restart).
    pub fn set_speaker(&self, speaker: Vec<f32>) {
        lock(&self.shared).next_speaker = Some(speaker);
    }

    /// Monitor the microphone unconverted (true) or convert it (false).
    pub fn set_passthrough(&self, on: bool) {
        self.passthrough_flag.store(on, Ordering::Relaxed);
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed) && lock(&self.shared).error.is_none()
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn status(&self) -> LiveStatus {
        let mut s = lock(&self.shared);
        let times: Vec<f32> = s.compute_ms.iter().copied().collect();
        let block_ms = 1000.0 * self.block as f32 / self.rate as f32;
        let mean = times.iter().sum::<f32>() / times.len().max(1) as f32;
        let p95 = percentile(&times, 0.95);
        let (in_level, out_level) = (s.in_level, s.out_level);
        let passthrough = self.passthrough_flag.load(Ordering::Relaxed);
        s.in_level = 0.0;
        s.out_level = 0.0;
        LiveStatus {
            running: self.running.load(Ordering::Relaxed) && s.error.is_none(),
            error: s.error.clone(),
            rate: self.rate,
            input: self.names.0.clone(),
            output: self.names.1.clone(),
            chunk_ms: block_ms,
            blocks: s.blocks,
            compute_mean_ms: mean,
            compute_p95_ms: p95,
            rtf: mean / block_ms,
            underruns: s.underruns,
            dropped: s.dropped,
            latency_ms: if passthrough {
                block_ms + p95
            } else {
                self.model_latency_ms + block_ms + p95 + self.resample_ms
            },
            in_level,
            out_level,
            elapsed_s: self.started.elapsed().as_secs_f32(),
            passthrough,
        }
    }

    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            // The input stream (owning the sender) is dropped with `self`; the
            // worker wakes up at the latest with the next microphone block.
            drop(worker); // detached: it exits on its own
        }
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        self.shutdown();
    }
}
