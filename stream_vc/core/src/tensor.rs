//! Minimal channel-major tensors and the layers StreamVC needs (batch size 1).
//!
//! A [`Tensor`] is `(channels, time)` stored row by row. All layers that look
//! at past samples (causal convolutions, transposed convolutions, the iSTFT)
//! keep that history in a [`States`] slot, so the same code runs offline (one
//! call, zero history = the zero padding of PyTorch) and chunk by chunk.

use anyhow::{Result, bail};

use crate::weights::Weights;

#[derive(Clone, Debug, Default)]
pub struct Tensor {
    pub c: usize,
    pub t: usize,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(c: usize, t: usize) -> Self {
        Self {
            c,
            t,
            data: vec![0.0; c * t],
        }
    }

    pub fn from_vec(c: usize, t: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), c * t);
        Self { c, t, data }
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.t..(i + 1) * self.t]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        let t = self.t;
        &mut self.data[i * t..(i + 1) * t]
    }

    /// Stack along channels: (a.c + b.c, t).
    pub fn cat_channels(&self, other: &Self) -> Self {
        debug_assert_eq!(self.t, other.t);
        let mut data = Vec::with_capacity(self.data.len() + other.data.len());
        data.extend_from_slice(&self.data);
        data.extend_from_slice(&other.data);
        Self::from_vec(self.c + other.c, self.t, data)
    }

    pub fn map_inplace(&mut self, f: impl Fn(f32) -> f32) {
        for v in &mut self.data {
            *v = f(*v);
        }
    }

    pub fn add_inplace(&mut self, other: &Self) {
        debug_assert_eq!(self.data.len(), other.data.len());
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }
}

pub fn elu(x: f32) -> f32 {
    if x > 0.0 { x } else { x.exp_m1() }
}

/// Exact GELU (PyTorch default): 0.5 x (1 + erf(x / sqrt 2)).
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// C (m x n) = A (m x k) * B (k x n) + beta * C, with arbitrary strides.
#[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
pub fn sgemm(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    (rsa, csa): (usize, usize),
    b: &[f32],
    (rsb, csb): (usize, usize),
    beta: f32,
    c: &mut [f32],
    (rsc, csc): (usize, usize),
) {
    if m == 0 || n == 0 {
        return;
    }
    let last = |rs: usize, cs: usize, r: usize, q: usize| (r - 1) * rs + (q - 1) * cs;
    assert!(
        k == 0 || a.len() > last(rsa, csa, m, k),
        "sgemm: A too small"
    );
    assert!(
        k == 0 || b.len() > last(rsb, csb, k, n),
        "sgemm: B too small"
    );
    assert!(c.len() > last(rsc, csc, m, n), "sgemm: C too small");
    // SAFETY: the asserts above keep every index inside the three slices, and
    // C does not alias A or B (it is a distinct &mut slice).
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            rsa as isize,
            csa as isize,
            b.as_ptr(),
            rsb as isize,
            csb as isize,
            beta,
            c.as_mut_ptr(),
            rsc as isize,
            csc as isize,
        );
    }
}

/// History buffers of every stateful layer of one stream.
#[derive(Clone, Debug, Default)]
pub struct States {
    bufs: Vec<Vec<f32>>,
}

/// Hands out state slots while a model is built.
#[derive(Debug, Default)]
pub struct StateLayout {
    sizes: Vec<usize>,
}

impl StateLayout {
    pub fn slot(&mut self, size: usize) -> usize {
        self.sizes.push(size);
        self.sizes.len() - 1
    }

    pub fn fresh(&self) -> States {
        States {
            bufs: self.sizes.iter().map(|&n| vec![0.0; n]).collect(),
        }
    }
}

impl States {
    fn get_mut(&mut self, slot: usize) -> &mut Vec<f32> {
        &mut self.bufs[slot]
    }
}

/// Linear layer (out, in) applied to every frame of a (in, T) tensor.
#[derive(Debug)]
pub struct Linear {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub n_in: usize,
    pub n_out: usize,
}

impl Linear {
    pub fn load(w: &Weights, name: &str) -> Result<Self> {
        let (shape, weight) = w.get(&format!("{name}.weight"))?;
        // (out, in) or a 1x1 convolution (out, in, 1).
        if !(shape.len() == 2 || (shape.len() == 3 && shape[2] == 1)) {
            bail!("{name}.weight: unexpected shape {shape:?}");
        }
        let (n_out, n_in) = (shape[0], shape[1]);
        let b = w.vec(&format!("{name}.bias"), n_out)?;
        Ok(Self {
            w: weight,
            b,
            n_in,
            n_out,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        debug_assert_eq!(x.c, self.n_in);
        let mut y = Tensor::zeros(self.n_out, x.t);
        for (o, row) in y.data.chunks_mut(x.t.max(1)).enumerate() {
            row.fill(self.b[o]);
        }
        sgemm(
            self.n_out,
            self.n_in,
            x.t,
            &self.w,
            (self.n_in, 1),
            &x.data,
            (x.t, 1),
            1.0,
            &mut y.data,
            (x.t, 1),
        );
        y
    }

    pub fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        self.forward(&Tensor::from_vec(x.len(), 1, x.to_vec())).data
    }
}

/// LayerNorm over the channels of every frame (eps 1e-5, affine).
#[derive(Debug)]
pub struct ChannelNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl ChannelNorm {
    pub fn load(w: &Weights, name: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            weight: w.vec(&format!("{name}.weight"), dim)?,
            bias: w.vec(&format!("{name}.bias"), dim)?,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn forward_inplace(&self, x: &mut Tensor) {
        let (c, t) = (x.c, x.t);
        for j in 0..t {
            let mut mean = 0.0_f32;
            for i in 0..c {
                mean += x.data[i * t + j];
            }
            mean /= c as f32;
            let mut var = 0.0_f32;
            for i in 0..c {
                let d = x.data[i * t + j] - mean;
                var = d.mul_add(d, var);
            }
            let inv = 1.0 / (var / c as f32 + 1e-5).sqrt();
            for i in 0..c {
                let v = &mut x.data[i * t + j];
                *v = ((*v - mean) * inv).mul_add(self.weight[i], self.bias[i]);
            }
        }
    }
}

/// Causal Conv1d: `(k - 1) * dilation + 1 - stride` samples of history.
#[derive(Debug)]
pub struct CausalConv1d {
    w: Vec<f32>, // (out, in / groups, k)
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    depthwise: bool,
    pad: usize,
    slot: usize,
}

impl CausalConv1d {
    /// `depthwise`: groups == channels (v2 ConvNeXt); otherwise groups == 1.
    pub fn load(
        w: &Weights,
        name: &str,
        (stride, dilation): (usize, usize),
        depthwise: bool,
        layout: &mut StateLayout,
    ) -> Result<Self> {
        let (shape, weight) = w.get(&format!("{name}.weight"))?;
        if shape.len() != 3 {
            bail!("{name}.weight: expected 3 dims, got {shape:?}");
        }
        let (c_out, per_group, k) = (shape[0], shape[1], shape[2]);
        let b = w.vec(&format!("{name}.bias"), c_out)?;
        if depthwise && per_group != 1 {
            bail!("{name}: not a depthwise kernel ({shape:?})");
        }
        let c_in = if depthwise { c_out } else { per_group };
        let span = (k - 1) * dilation + 1;
        if span < stride {
            bail!("{name}: kernel shorter than the stride");
        }
        let pad = span - stride;
        let slot = layout.slot(c_in * pad);
        Ok(Self {
            w: weight,
            b,
            c_in,
            c_out,
            k,
            stride,
            dilation,
            depthwise,
            pad,
            slot,
        })
    }

    pub const fn stride(&self) -> usize {
        self.stride
    }

    pub fn forward(&self, x: &Tensor, states: &mut States) -> Result<Tensor> {
        if x.c != self.c_in {
            bail!("conv: {} input channels, expected {}", x.c, self.c_in);
        }
        if !x.t.is_multiple_of(self.stride) {
            bail!(
                "conv: {} samples are not a multiple of the stride {}",
                x.t,
                self.stride
            );
        }
        // Padded input: history (pad) + x (t), per channel.
        let (pad, t) = (self.pad, x.t);
        let len = pad + t;
        let state = states.get_mut(self.slot);
        let mut xp = vec![0.0_f32; self.c_in * len];
        for i in 0..self.c_in {
            let row = &mut xp[i * len..(i + 1) * len];
            row[..pad].copy_from_slice(&state[i * pad..(i + 1) * pad]);
            row[pad..].copy_from_slice(x.row(i));
        }
        for i in 0..self.c_in {
            state[i * pad..(i + 1) * pad].copy_from_slice(&xp[i * len + t..(i + 1) * len]);
        }
        let t_out = t / self.stride;
        let mut y = Tensor::zeros(self.c_out, t_out);
        for (o, row) in y.data.chunks_mut(t_out.max(1)).enumerate() {
            row.fill(self.b[o]);
        }
        let (k, s, d) = (self.k, self.stride, self.dilation);
        if self.depthwise {
            for c in 0..self.c_out {
                let wk = &self.w[c * k..(c + 1) * k];
                let src = &xp[c * len..(c + 1) * len];
                let dst = y.row_mut(c);
                for (j, out) in dst.iter_mut().enumerate() {
                    let base = j * s;
                    let mut acc = 0.0;
                    for (kk, wv) in wk.iter().enumerate() {
                        acc += wv * src[base + kk * d];
                    }
                    *out += acc;
                }
            }
        } else if k == 1 && s == 1 {
            sgemm(
                self.c_out,
                self.c_in,
                t_out,
                &self.w,
                (self.c_in, 1),
                &xp,
                (len, 1),
                1.0,
                &mut y.data,
                (t_out, 1),
            );
        } else {
            // im2col: (c_in * k, t_out)
            let rows = self.c_in * k;
            let mut cols = vec![0.0_f32; rows * t_out];
            for i in 0..self.c_in {
                let src = &xp[i * len..(i + 1) * len];
                for kk in 0..k {
                    let dst = &mut cols[(i * k + kk) * t_out..(i * k + kk + 1) * t_out];
                    for (j, v) in dst.iter_mut().enumerate() {
                        *v = src[j * s + kk * d];
                    }
                }
            }
            sgemm(
                self.c_out,
                rows,
                t_out,
                &self.w,
                (rows, 1),
                &cols,
                (t_out, 1),
                1.0,
                &mut y.data,
                (t_out, 1),
            );
        }
        Ok(y)
    }
}

/// ConvTranspose1d (kernel = 2 * stride) with the future-dependent tail
/// carried to the next chunk (overlap-add).
#[derive(Debug)]
pub struct CausalConvTranspose1d {
    w: Vec<f32>, // (in, out, k)
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    slot: usize,
}

impl CausalConvTranspose1d {
    pub fn load(w: &Weights, name: &str, stride: usize, layout: &mut StateLayout) -> Result<Self> {
        let (shape, weight) = w.get(&format!("{name}.weight"))?;
        if shape.len() != 3 || shape[2] < stride {
            bail!("{name}.weight: unexpected shape {shape:?}");
        }
        let (c_in, c_out, k) = (shape[0], shape[1], shape[2]);
        let b = w.vec(&format!("{name}.bias"), c_out)?;
        let slot = layout.slot(c_out * (k - stride));
        Ok(Self {
            w: weight,
            b,
            c_in,
            c_out,
            k,
            stride,
            slot,
        })
    }

    pub fn forward(&self, x: &Tensor, states: &mut States) -> Result<Tensor> {
        if x.c != self.c_in {
            bail!("conv_t: {} input channels, expected {}", x.c, self.c_in);
        }
        let (k, s, t) = (self.k, self.stride, x.t);
        // M = W^T x: (c_out * k, t); W is (c_in, c_out * k) row-major.
        let mk = self.c_out * k;
        let mut m = vec![0.0_f32; mk * t];
        sgemm(
            mk,
            self.c_in,
            t,
            &self.w,
            (1, mk),
            &x.data,
            (t, 1),
            0.0,
            &mut m,
            (t, 1),
        );
        let full = if t == 0 { 0 } else { (t - 1) * s + k };
        let trim = k - s;
        let mut y = vec![0.0_f32; self.c_out * full.max(trim)];
        let width = full.max(trim);
        for o in 0..self.c_out {
            let dst = &mut y[o * width..(o + 1) * width];
            for kk in 0..k {
                let src = &m[(o * k + kk) * t..(o * k + kk + 1) * t];
                for (j, v) in src.iter().enumerate() {
                    dst[j * s + kk] += v;
                }
            }
        }
        let state = states.get_mut(self.slot);
        let t_out = t * s;
        let mut out = Tensor::zeros(self.c_out, t_out);
        for o in 0..self.c_out {
            let row = &mut y[o * width..(o + 1) * width];
            for (v, carry) in row[..trim].iter_mut().zip(&state[o * trim..(o + 1) * trim]) {
                *v += carry;
            }
            state[o * trim..(o + 1) * trim].copy_from_slice(&row[t_out..t_out + trim]);
            let bias = self.b[o];
            for (dst, v) in out.row_mut(o).iter_mut().zip(&row[..t_out]) {
                *dst = v + bias;
            }
        }
        Ok(out)
    }
}

/// Causal inverse STFT: (2 * bins, K) [log-magnitude; phase] -> K * hop samples.
#[derive(Debug)]
pub struct CausalIstft {
    n_fft: usize,
    hop: usize,
    bins: usize,
    basis: Vec<f32>, // (n_fft, 2 * bins): windowed inverse real DFT
    slot: usize,
}

impl CausalIstft {
    #[allow(clippy::cast_precision_loss)]
    pub fn new(n_fft: usize, hop: usize, layout: &mut StateLayout) -> Result<Self> {
        if hop == 0 || !n_fft.is_multiple_of(hop) || !n_fft.is_multiple_of(2) {
            bail!("istft: n_fft ({n_fft}) must be an even multiple of the hop ({hop})");
        }
        let bins = n_fft / 2 + 1;
        let n = n_fft as f64;
        let scale = 2.0 * hop as f64 / n; // overlapping Hann windows sum to n / (2 hop)
        let mut basis = vec![0.0_f32; n_fft * 2 * bins];
        for i in 0..n_fft {
            let w = 0.5_f64.mul_add(-(2.0 * std::f64::consts::PI * i as f64 / n).cos(), 0.5);
            for kb in 0..bins {
                // irfft: DC and Nyquist once (imaginary parts ignored), others twice.
                let edge = kb == 0 || kb == n_fft / 2;
                let mult = if edge { 1.0 } else { 2.0 } / n;
                let ang = 2.0 * std::f64::consts::PI * (kb * i) as f64 / n;
                basis[i * 2 * bins + kb] = (mult * ang.cos() * w * scale) as f32;
                basis[i * 2 * bins + bins + kb] = if edge {
                    0.0
                } else {
                    (-mult * ang.sin() * w * scale) as f32
                };
            }
        }
        let slot = layout.slot(n_fft - hop);
        Ok(Self {
            n_fft,
            hop,
            bins,
            basis,
            slot,
        })
    }

    pub fn forward(&self, head: &Tensor, states: &mut States) -> Result<Vec<f32>> {
        if head.c != 2 * self.bins {
            bail!("istft: {} channels, expected {}", head.c, 2 * self.bins);
        }
        let k = head.t;
        // Real / imaginary parts from log-magnitude and phase (f32 like PyTorch).
        let max_log = 100.0_f32.ln();
        let mut spec = Tensor::zeros(2 * self.bins, k);
        for b in 0..self.bins {
            for j in 0..k {
                let mag = head.data[b * k + j].min(max_log).exp();
                let ph = head.data[(self.bins + b) * k + j];
                spec.data[b * k + j] = mag * ph.cos();
                spec.data[(self.bins + b) * k + j] = mag * ph.sin();
            }
        }
        // Frames: (n_fft, K) = basis (n_fft, 2 bins) * spec (2 bins, K).
        let mut frames = vec![0.0_f32; self.n_fft * k];
        sgemm(
            self.n_fft,
            2 * self.bins,
            k,
            &self.basis,
            (2 * self.bins, 1),
            &spec.data,
            (k, 1),
            0.0,
            &mut frames,
            (k, 1),
        );
        let tail = self.n_fft - self.hop;
        let mut y = vec![0.0_f32; k * self.hop + tail];
        for j in 0..k {
            for i in 0..self.n_fft {
                y[j * self.hop + i] += frames[i * k + j];
            }
        }
        let state = states.get_mut(self.slot);
        for (v, carry) in y[..tail].iter_mut().zip(state.iter()) {
            *v += carry;
        }
        state.copy_from_slice(&y[k * self.hop..]);
        y.truncate(k * self.hop);
        Ok(y)
    }
}
