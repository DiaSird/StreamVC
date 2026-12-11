//! File conversion with the same modes and statistics as the Python
//! `StreamVCEngine.convert` (utils/inference.py):
//!
//! * offline: the whole source in one pass, utterance f0 statistics,
//! * streaming: chunks of `chunk_frames` x 20 ms exactly like a live stream,
//!   with running f0 statistics; every chunk is timed, which gives the RTF and
//!   the end-to-end latency (architectural latency + buffering + p95 compute).

use std::time::Instant;

use anyhow::Result;
use serde::Serialize;

use crate::model::Model;
use crate::pitch::Whitening;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Streaming,
    Offline,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Stats {
    pub mode: String,
    pub duration_s: f32,
    pub elapsed_s: f32,
    pub speaker_ms: f32,
    pub rtf: f32,
    pub architectural_latency_ms: f32,
    /// Streaming only.
    pub chunk_ms: f32,
    pub chunks: usize,
    pub chunk_compute_mean_ms: f32,
    pub chunk_compute_p95_ms: f32,
    pub latency_ms: f32,
    pub realtime: bool,
}

/// 95th percentile like `torch.quantile` (linear interpolation).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn percentile(values: &[f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(f32::total_cmp);
    let pos = q * (v.len() - 1) as f32;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    (v[hi] - v[lo]).mul_add(pos - lo as f32, v[lo])
}

fn ms_since(t: Instant) -> f32 {
    t.elapsed().as_secs_f32() * 1000.0
}

/// Convert `source` (model rate) to the voice of `reference` (model rate).
/// Returns the converted audio aligned to the source, and statistics.
#[allow(clippy::cast_precision_loss)]
pub fn convert(
    model: &Model,
    source: &[f32],
    reference: &[f32],
    mode: Mode,
    chunk_frames: usize,
) -> Result<(Vec<f32>, Stats)> {
    let sr = model.sample_rate() as f32;
    let t0 = Instant::now();
    let speaker = model.speaker_embedding(reference)?;
    let speaker_ms = ms_since(t0);
    let duration = source.len() as f32 / sr;
    let (hop, delay, len) = (model.hop(), model.delay(), source.len());

    let mut stats = Stats {
        duration_s: duration,
        speaker_ms,
        architectural_latency_ms: model.latency_ms(),
        ..Stats::default()
    };
    let out = match mode {
        Mode::Offline => {
            let total = (len + delay).div_ceil(hop) * hop;
            let mut x = source.to_vec();
            x.resize(total, 0.0);
            let t = Instant::now();
            let mut stream = model.new_stream(speaker, Whitening::Utterance);
            let y = model.process(&x, &mut stream)?;
            let elapsed = ms_since(t) / 1000.0;
            stats.mode = "offline".into();
            stats.rtf = elapsed / duration.max(1e-6);
            stats.elapsed_s = elapsed + speaker_ms / 1000.0;
            y[delay..delay + len].to_vec()
        }
        Mode::Streaming => {
            let chunk = chunk_frames.max(1) * hop;
            let total = (len + delay).div_ceil(chunk) * chunk;
            let mut x = source.to_vec();
            x.resize(total, 0.0);
            let mut stream = model.new_stream(speaker, Whitening::Running);
            let mut y = Vec::with_capacity(total);
            let mut times = Vec::with_capacity(total / chunk);
            for piece in x.chunks(chunk) {
                let t = Instant::now();
                y.extend(model.process(piece, &mut stream)?);
                times.push(ms_since(t));
            }
            let chunk_ms = 1000.0 * chunk as f32 / sr;
            let mean = times.iter().sum::<f32>() / times.len().max(1) as f32;
            let p95 = percentile(&times, 0.95);
            let buffering = chunk_ms - 1000.0 * hop as f32 / sr;
            stats.mode = "streaming".into();
            stats.chunk_ms = chunk_ms;
            stats.chunks = times.len();
            stats.chunk_compute_mean_ms = mean;
            stats.chunk_compute_p95_ms = p95;
            stats.rtf = mean / chunk_ms;
            stats.latency_ms = model.latency_ms() + buffering + p95;
            stats.realtime = p95 < chunk_ms;
            stats.elapsed_s = (times.iter().sum::<f32>() + speaker_ms) / 1000.0;
            y[delay..delay + len].to_vec()
        }
    };
    Ok((out, stats))
}
