//! Windowed-sinc polyphase resampler (port of `utils/resample.py`), offline
//! and streaming. Same filter (6 zero crossings, roll-off 0.99), so the Rust
//! app resamples exactly like the Python tools.

const LOWPASS_WIDTH: f64 = 6.0;
const ROLLOFF: f64 = 0.99;

const fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[derive(Clone, Debug)]
struct Filter {
    orig: usize,
    new: usize,
    width: usize,
    taps: usize,
    kernel: Vec<f32>, // (new, taps)
}

impl Filter {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn new(orig_sr: u32, new_sr: u32) -> Self {
        let g = gcd(orig_sr, new_sr);
        let (orig, new) = ((orig_sr / g) as usize, (new_sr / g) as usize);
        let base = orig.min(new) as f64 * ROLLOFF;
        let width = (LOWPASS_WIDTH * orig as f64 / base).ceil() as usize;
        let taps = 2 * width + orig;
        let mut kernel = vec![0.0_f32; new * taps];
        for ph in 0..new {
            for i in 0..taps {
                let idx = (i as f64 - width as f64) / orig as f64;
                let t =
                    ((-(ph as f64) / new as f64 + idx) * base).clamp(-LOWPASS_WIDTH, LOWPASS_WIDTH);
                let window = (t * std::f64::consts::PI / LOWPASS_WIDTH / 2.0)
                    .cos()
                    .powi(2);
                let tp = t * std::f64::consts::PI;
                let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
                kernel[ph * taps + i] = (sinc * window * (base / orig as f64)) as f32;
            }
        }
        Self {
            orig,
            new,
            width,
            taps,
            kernel,
        }
    }

    /// Output block `blk` from `x`, where x[0] is input sample `x_start`;
    /// samples outside x are zero.
    fn block(&self, x: &[f32], x_start: isize, blk: usize, out: &mut Vec<f32>) {
        #[allow(clippy::cast_possible_wrap)]
        let first = (blk * self.orig) as isize - self.width as isize - x_start;
        for ph in 0..self.new {
            let k = &self.kernel[ph * self.taps..(ph + 1) * self.taps];
            let mut acc = 0.0_f32;
            for (i, kv) in k.iter().enumerate() {
                #[allow(clippy::cast_possible_wrap)]
                let pos = first + i as isize;
                if pos >= 0 {
                    #[allow(clippy::cast_sign_loss)]
                    if let Some(v) = x.get(pos as usize) {
                        acc += kv * v;
                    }
                }
            }
            out.push(acc);
        }
    }
}

/// Resample a whole signal; output length = ceil(len * new_sr / orig_sr).
pub fn resample(x: &[f32], orig_sr: u32, new_sr: u32) -> Vec<f32> {
    if orig_sr == new_sr {
        return x.to_vec();
    }
    let f = Filter::new(orig_sr, new_sr);
    let target = (x.len() * f.new).div_ceil(f.orig);
    let mut out = Vec::with_capacity(target + f.new);
    let mut blk = 0;
    while out.len() < target {
        f.block(x, 0, blk, &mut out);
        blk += 1;
    }
    out.truncate(target);
    out
}

/// Chunk-by-chunk resampler: concatenated outputs equal [`resample`] of the
/// concatenated input, delayed by [`Self::delay`] input samples.
#[derive(Clone, Debug)]
pub struct StreamResampler {
    filter: Option<Filter>,
    buffer: Vec<f32>,
    start: usize, // global index of buffer[0]
    next_block: usize,
}

impl StreamResampler {
    pub fn new(orig_sr: u32, new_sr: u32) -> Self {
        let filter = (orig_sr != new_sr).then(|| Filter::new(orig_sr, new_sr));
        Self {
            filter,
            buffer: Vec::new(),
            start: 0,
            next_block: 0,
        }
    }

    /// Input samples between a sample arriving and its output.
    pub fn delay(&self) -> usize {
        self.filter.as_ref().map_or(0, |f| f.width + f.orig)
    }

    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        let Some(f) = &self.filter else {
            return x.to_vec();
        };
        self.buffer.extend_from_slice(x);
        let end = self.start + self.buffer.len();
        let mut out = Vec::new();
        // Block b needs input up to b * orig + width + orig (exclusive).
        while self.next_block * f.orig + f.width + f.orig <= end {
            #[allow(clippy::cast_possible_wrap)]
            f.block(&self.buffer, self.start as isize, self.next_block, &mut out);
            self.next_block += 1;
        }
        // Keep what the next block still needs (from next_block * orig - width).
        let keep_from = (self.next_block * f.orig).saturating_sub(f.width);
        if keep_from > self.start {
            let drop = (keep_from - self.start).min(self.buffer.len());
            self.buffer.drain(..drop);
            self.start += drop;
        }
        out
    }
}
