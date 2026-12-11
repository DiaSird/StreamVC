//! Yin f0 + energy side features (port of `models/pitch.py`).
//!
//! Per 20 ms frame, over a 60 ms window ending at the frame: for each of the
//! thresholds 0.05 / 0.1 / 0.15 the whitened log f0, the cumulative mean
//! normalized difference at the chosen period and an unvoiced flag, plus the
//! frame energy -> 10 features. Whitening uses running statistics while
//! streaming and utterance statistics offline.

use crate::tensor::Tensor;

pub const NUM_FEATURES: usize = 10;
const THRESHOLDS: [f32; 3] = [0.05, 0.1, 0.15];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Whitening {
    /// Running mean / variance from the start of the stream (real time).
    Running,
    /// Mean / variance of the whole input of the call (offline conversion).
    Utterance,
}

#[derive(Debug)]
pub struct Pitch {
    sample_rate: f32,
    hop: usize,
    window: usize,
    tau_max: usize,
    tau_min: usize,
    integration: usize,
    silence_var: f32,
    prior_frames: f32,
    prior_var: f32,
}

/// History of one stream: the last `window - hop` samples and running sums.
#[derive(Clone, Debug)]
pub struct PitchState {
    past: Vec<f32>,
    sums: [[f64; 3]; 3], // per threshold: n, sum log f0, sum log f0^2
}

impl Pitch {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn new(sample_rate: u32, hop: usize) -> Self {
        let sr = sample_rate as f32;
        let window = 3 * hop;
        let tau_max = ((sr / 50.0) as usize).min(window / 2);
        let tau_min = ((sr / 800.0) as usize).max(2);
        Self {
            sample_rate: sr,
            hop,
            window,
            tau_max,
            tau_min,
            integration: window - tau_max,
            silence_var: 10_f32.powi(-6),
            prior_frames: 10.0,
            prior_var: 0.25 * 0.25,
        }
    }

    pub fn fresh_state(&self) -> PitchState {
        PitchState {
            past: vec![0.0; self.window - self.hop],
            sums: [[0.0; 3]; 3],
        }
    }

    /// Yin on one window: (f0, cmnd, unvoiced) per threshold.
    #[allow(clippy::cast_precision_loss, clippy::needless_range_loop)]
    fn yin(&self, x: &[f32]) -> [(f32, f32, bool); 3] {
        let (w, tau_max) = (self.integration, self.tau_max);
        let mut d = vec![0.0_f64; tau_max + 1];
        for (tau, dv) in d.iter_mut().enumerate().skip(1) {
            let mut acc = 0.0_f64;
            for j in 0..w {
                let diff = f64::from(x[j]) - f64::from(x[j + tau]);
                acc = f64::mul_add(diff, diff, acc);
            }
            *dv = acc;
        }
        let mut cmnd = vec![1.0_f32; tau_max + 1];
        let mut cum = 0.0_f64;
        for tau in 1..=tau_max {
            cum += d[tau];
            cmnd[tau] = (d[tau] * tau as f64 / cum.max(1e-8)) as f32;
        }
        for v in cmnd.iter_mut().take(self.tau_min) {
            *v = 2.0;
        }
        let local_min = |tau: usize| tau == tau_max || cmnd[tau] <= cmnd[tau + 1];
        // Global minimum (first one), the fallback without a threshold hit.
        let mut best = 0;
        for tau in 1..=tau_max {
            if cmnd[tau] < cmnd[best] {
                best = tau;
            }
        }
        let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
        let var = x
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / x.len() as f64;
        let silent = (var as f32) < self.silence_var;

        let mut out = [(0.0, 0.0, true); 3];
        for (slot, thr) in out.iter_mut().zip(THRESHOLDS) {
            let hit = (0..=tau_max).find(|&tau| cmnd[tau] < thr && local_min(tau));
            let tau = hit.unwrap_or(best);
            let left = cmnd[tau.saturating_sub(1)];
            let mid = cmnd[tau];
            let right = cmnd[(tau + 1).min(tau_max)];
            let denom = 2.0_f32.mul_add(-mid, left) + right;
            let shift = if denom.abs() > 1e-8 {
                0.5 * (left - right) / denom
            } else {
                0.0
            };
            let period = tau as f32 + shift.clamp(-1.0, 1.0);
            let f0 = self.sample_rate / period.max(1.0);
            *slot = (f0, mid.clamp(0.0, 2.0), hit.is_none() || silent);
        }
        out
    }

    /// Samples (multiple of hop) -> features (10, samples / hop).
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn forward(&self, wav: &[f32], state: &mut PitchState, mode: Whitening) -> Tensor {
        let frames = wav.len() / self.hop;
        let context = self.window - self.hop;
        let mut x = Vec::with_capacity(context + wav.len());
        x.extend_from_slice(&state.past);
        x.extend_from_slice(wav);
        state.past.copy_from_slice(&x[x.len() - context..]);

        let mut raw = Vec::with_capacity(frames);
        let mut energy = Vec::with_capacity(frames);
        for t in 0..frames {
            let win = &x[t * self.hop..t * self.hop + self.window];
            raw.push(self.yin(win));
            let centre = &win[context / 2..context / 2 + self.hop];
            let m = centre.iter().sum::<f32>() / self.hop as f32;
            let v = centre.iter().map(|&s| (s - m) * (s - m)).sum::<f32>() / self.hop as f32;
            energy.push((v + 1e-6).ln() / 10.0);
        }

        let mut feats = Tensor::zeros(NUM_FEATURES, frames);
        for k in 0..3 {
            let log_f0 = |t: usize| -> (f64, bool) {
                let (f0, _, unvoiced) = raw[t][k];
                (if unvoiced { 0.0 } else { f64::from(f0.ln()) }, !unvoiced)
            };
            let mut sums = state.sums[k];
            if mode == Whitening::Utterance {
                sums = [0.0; 3];
                for t in 0..frames {
                    let (lf, voiced) = log_f0(t);
                    if voiced {
                        sums[0] += 1.0;
                        sums[1] += lf;
                        sums[2] = f64::mul_add(lf, lf, sums[2]);
                    }
                }
            }
            for t in 0..frames {
                let (lf, voiced) = log_f0(t);
                if mode == Whitening::Running && voiced {
                    sums[0] += 1.0;
                    sums[1] += lf;
                    sums[2] = f64::mul_add(lf, lf, sums[2]);
                }
                let n = sums[0];
                let mean = sums[1] / n.max(1.0);
                let prior = f64::from(self.prior_frames);
                let var = f64::mul_add(
                    prior,
                    f64::from(self.prior_var),
                    (n * mean).mul_add(-mean, sums[2]),
                ) / (n + prior);
                let white = if voiced {
                    (lf - mean) / var.max(1e-4).sqrt()
                } else {
                    0.0
                };
                let (_, cmnd, unvoiced) = raw[t][k];
                feats.data[k * frames + t] = white as f32;
                feats.data[(3 + k) * frames + t] = cmnd;
                feats.data[(6 + k) * frames + t] = if unvoiced { 1.0 } else { 0.0 };
            }
            if mode == Whitening::Running {
                state.sums[k] = sums;
            }
        }
        feats.row_mut(9).copy_from_slice(&energy);
        feats
    }
}
