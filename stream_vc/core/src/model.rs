//! StreamVC generator (v1 = paper, v2 = ConvNeXt + iSTFT), batch size 1.
//!
//! Mirrors `models/streamvc.py` and `models/streamvc_v2.py`. One [`Model`] is
//! immutable and shared; every conversion owns a [`Stream`] with the history
//! of all causal layers, the f0 statistics and the speaker embedding.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::pitch::{NUM_FEATURES, Pitch, PitchState, Whitening};
use crate::tensor::{
    CausalConv1d, CausalConvTranspose1d, CausalIstft, ChannelNorm, Linear, StateLayout, States,
    Tensor, elu, gelu,
};
use crate::weights::{Config, Weights};

const STRIDES: [usize; 4] = [2, 4, 5, 8];

// ------------------------------------------------------------------- v1
#[derive(Debug)]
struct ResidualUnit {
    conv1: CausalConv1d,
    conv2: CausalConv1d,
}

impl ResidualUnit {
    fn load(w: &Weights, name: &str, dilation: usize, l: &mut StateLayout) -> Result<Self> {
        Ok(Self {
            conv1: CausalConv1d::load(w, &format!("{name}.conv1.conv"), (1, dilation), false, l)?,
            conv2: CausalConv1d::load(w, &format!("{name}.conv2.conv"), (1, 1), false, l)?,
        })
    }

    fn forward(&self, x: &Tensor, s: &mut States) -> Result<Tensor> {
        let mut h = x.clone();
        h.map_inplace(elu);
        let mut h = self.conv1.forward(&h, s)?;
        h.map_inplace(elu);
        let mut h = self.conv2.forward(&h, s)?;
        h.add_inplace(x);
        Ok(h)
    }
}

#[derive(Debug)]
struct V1Encoder {
    stem: CausalConv1d,
    blocks: Vec<(Vec<ResidualUnit>, CausalConv1d)>,
    head: CausalConv1d,
}

impl V1Encoder {
    fn load(w: &Weights, name: &str, l: &mut StateLayout) -> Result<Self> {
        let stem = CausalConv1d::load(w, &format!("{name}.stem.conv"), (1, 1), false, l)?;
        let mut blocks = Vec::new();
        for (i, &s) in STRIDES.iter().enumerate() {
            let b = format!("{name}.blocks.{i}");
            let units = [1, 3, 9]
                .iter()
                .enumerate()
                .map(|(u, &d)| ResidualUnit::load(w, &format!("{b}.units.{u}"), d, l))
                .collect::<Result<Vec<_>>>()?;
            let down = CausalConv1d::load(w, &format!("{b}.down.conv"), (s, 1), false, l)?;
            blocks.push((units, down));
        }
        let head = CausalConv1d::load(w, &format!("{name}.head.conv"), (1, 1), false, l)?;
        Ok(Self { stem, blocks, head })
    }

    fn forward(&self, wav: &Tensor, s: &mut States) -> Result<Tensor> {
        let mut x = self.stem.forward(wav, s)?;
        for (units, down) in &self.blocks {
            for unit in units {
                x = unit.forward(&x, s)?;
            }
            x.map_inplace(elu);
            x = down.forward(&x, s)?;
        }
        x.map_inplace(elu);
        self.head.forward(&x, s)
    }
}

/// gamma / beta of one FiLM layer for a given speaker (constant per stream).
#[derive(Debug)]
struct Film {
    gamma: Linear,
    beta: Linear,
}

#[derive(Debug)]
struct V1DecoderBlock {
    up: CausalConvTranspose1d,
    units: Vec<ResidualUnit>,
    films: Vec<Film>,
}

#[derive(Debug)]
struct V1Decoder {
    stem: CausalConv1d,
    blocks: Vec<V1DecoderBlock>,
    head: CausalConv1d,
}

impl V1Decoder {
    fn load(w: &Weights, l: &mut StateLayout) -> Result<Self> {
        let stem = CausalConv1d::load(w, "decoder.stem.conv", (1, 1), false, l)?;
        let mut blocks = Vec::new();
        for (i, &s) in STRIDES.iter().rev().enumerate() {
            let b = format!("decoder.blocks.{i}");
            let up = CausalConvTranspose1d::load(w, &format!("{b}.up.conv"), s, l)?;
            let units = [1, 3, 9]
                .iter()
                .enumerate()
                .map(|(u, &d)| ResidualUnit::load(w, &format!("{b}.units.{u}"), d, l))
                .collect::<Result<Vec<_>>>()?;
            let films = (0..3)
                .map(|f| {
                    Ok(Film {
                        gamma: Linear::load(w, &format!("{b}.films.{f}.gamma"))?,
                        beta: Linear::load(w, &format!("{b}.films.{f}.beta"))?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            blocks.push(V1DecoderBlock { up, units, films });
        }
        let head = CausalConv1d::load(w, "decoder.head.conv", (1, 1), false, l)?;
        Ok(Self { stem, blocks, head })
    }

    /// Per-speaker FiLM coefficients, in block / unit order: (1 + gamma, beta).
    fn condition(&self, spk: &[f32]) -> Vec<(Vec<f32>, Vec<f32>)> {
        self.blocks
            .iter()
            .flat_map(|b| b.films.iter())
            .map(|f| {
                let g = f.gamma.forward_vec(spk).iter().map(|v| 1.0 + v).collect();
                (g, f.beta.forward_vec(spk))
            })
            .collect()
    }

    fn forward(
        &self,
        x: &Tensor,
        cond: &[(Vec<f32>, Vec<f32>)],
        s: &mut States,
    ) -> Result<Vec<f32>> {
        let mut x = self.stem.forward(x, s)?;
        let mut films = cond.iter();
        for block in &self.blocks {
            x.map_inplace(elu);
            x = block.up.forward(&x, s)?;
            for unit in &block.units {
                x = unit.forward(&x, s)?;
                let (g, b) = films.next().context("FiLM count")?;
                apply_film(&mut x, g, b);
            }
        }
        x.map_inplace(elu);
        let mut y = self.head.forward(&x, s)?;
        y.map_inplace(f32::tanh);
        Ok(y.data)
    }
}

fn apply_film(x: &mut Tensor, gain: &[f32], shift: &[f32]) {
    for c in 0..x.c {
        let (g, b) = (gain[c], shift[c]);
        for v in x.row_mut(c) {
            *v = f32::mul_add(*v, g, b);
        }
    }
}

#[derive(Debug)]
struct AttentionPooling {
    query: Vec<f32>,
    key: Linear,
}

impl AttentionPooling {
    #[allow(clippy::cast_precision_loss)]
    fn forward(&self, h: &Tensor) -> Vec<f32> {
        let keys = self.key.forward(h); // (D, T)
        let scale = 1.0 / (h.c as f32).sqrt();
        let scores: Vec<f32> = (0..h.t)
            .map(|t| {
                (0..h.c)
                    .map(|c| keys.data[c * h.t + t] * self.query[c])
                    .sum::<f32>()
                    * scale
            })
            .collect();
        let weights = softmax(&scores);
        (0..h.c)
            .map(|c| h.row(c).iter().zip(&weights).map(|(v, a)| v * a).sum())
            .collect()
    }
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

// ------------------------------------------------------------------- v2
#[derive(Debug)]
struct ConvNeXt {
    dwconv: CausalConv1d,
    norm: ChannelNorm,
    film: Option<Linear>,
    pw1: Linear,
    pw2: Linear,
    scale: Vec<f32>,
}

impl ConvNeXt {
    fn load(
        w: &Weights,
        name: &str,
        dim: usize,
        dilation: usize,
        l: &mut StateLayout,
    ) -> Result<Self> {
        let film_name = format!("{name}.film");
        Ok(Self {
            dwconv: CausalConv1d::load(w, &format!("{name}.dwconv.conv"), (1, dilation), true, l)?,
            norm: ChannelNorm::load(w, &format!("{name}.norm"), dim)?,
            film: if w.contains(&format!("{film_name}.weight")) {
                Some(Linear::load(w, &film_name)?)
            } else {
                None
            },
            pw1: Linear::load(w, &format!("{name}.pw1"))?,
            pw2: Linear::load(w, &format!("{name}.pw2"))?,
            scale: w.vec(&format!("{name}.scale"), dim)?,
        })
    }

    /// FiLM coefficients for a speaker: (1 + gamma, beta), or None.
    fn condition(&self, spk: &[f32]) -> Option<(Vec<f32>, Vec<f32>)> {
        self.film.as_ref().map(|f| {
            let gb = f.forward_vec(spk);
            let dim = gb.len() / 2;
            (
                gb[..dim].iter().map(|v| 1.0 + v).collect(),
                gb[dim..].to_vec(),
            )
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cond: Option<&(Vec<f32>, Vec<f32>)>,
        s: &mut States,
    ) -> Result<Tensor> {
        let mut h = self.dwconv.forward(x, s)?;
        self.norm.forward_inplace(&mut h);
        if let Some((g, b)) = cond {
            apply_film(&mut h, g, b);
        }
        let mut h = self.pw1.forward(&h);
        h.map_inplace(gelu);
        let mut h = self.pw2.forward(&h);
        for c in 0..h.c {
            let sc = self.scale[c];
            for (v, base) in h.row_mut(c).iter_mut().zip(x.row(c)) {
                *v = base + *v * sc;
            }
        }
        Ok(h)
    }
}

fn dilations(n: usize) -> impl Iterator<Item = usize> {
    (0..n).map(|i| [1, 2, 4][i % 3])
}

#[derive(Debug)]
struct V2Encoder {
    stem: Vec<CausalConv1d>,
    fast: Vec<ConvNeXt>,
    fast_norm: ChannelNorm,
    down: CausalConv1d,
    slow: Vec<ConvNeXt>,
    norm: ChannelNorm,
    head: Linear,
}

impl V2Encoder {
    fn load(
        w: &Weights,
        name: &str,
        width: usize,
        blocks: usize,
        l: &mut StateLayout,
    ) -> Result<Self> {
        let stem = [5, 4, 4]
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                CausalConv1d::load(w, &format!("{name}.stem.{i}.conv"), (s, 1), false, l)
            })
            .collect::<Result<Vec<_>>>()?;
        let fast = [1, 2]
            .iter()
            .enumerate()
            .map(|(i, &d)| ConvNeXt::load(w, &format!("{name}.fast.{i}"), width / 2, d, l))
            .collect::<Result<Vec<_>>>()?;
        let fast_norm = ChannelNorm::load(w, &format!("{name}.fast_norm"), width / 2)?;
        let down = CausalConv1d::load(w, &format!("{name}.down.conv"), (4, 1), false, l)?;
        let slow = dilations(blocks)
            .enumerate()
            .map(|(i, d)| ConvNeXt::load(w, &format!("{name}.slow.{i}"), width, d, l))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            stem,
            fast,
            fast_norm,
            down,
            slow,
            norm: ChannelNorm::load(w, &format!("{name}.norm"), width)?,
            head: Linear::load(w, &format!("{name}.head"))?,
        })
    }

    fn forward(&self, wav: &Tensor, s: &mut States) -> Result<Tensor> {
        let mut x = wav.clone();
        for conv in &self.stem {
            x = conv.forward(&x, s)?;
            x.map_inplace(gelu);
        }
        for block in &self.fast {
            x = block.forward(&x, None, s)?;
        }
        self.fast_norm.forward_inplace(&mut x);
        x = self.down.forward(&x, s)?;
        for block in &self.slow {
            x = block.forward(&x, None, s)?;
        }
        self.norm.forward_inplace(&mut x);
        Ok(self.head.forward(&x))
    }
}

#[derive(Debug)]
struct MultiQueryPooling {
    queries: Vec<f32>, // (H, D)
    heads: usize,
    key: Linear,
    out: Linear,
}

impl MultiQueryPooling {
    #[allow(clippy::cast_precision_loss)]
    fn forward(&self, h: &Tensor) -> Vec<f32> {
        let (d, t) = (h.c, h.t);
        let keys = self.key.forward(h);
        let scale = 1.0 / (d as f32).sqrt();
        let mut pooled = Vec::with_capacity(self.heads * d);
        for q in self.queries.chunks(d) {
            let scores: Vec<f32> = (0..t)
                .map(|j| (0..d).map(|c| keys.data[c * t + j] * q[c]).sum::<f32>() * scale)
                .collect();
            let a = softmax(&scores);
            pooled.extend((0..d).map(|c| h.row(c).iter().zip(&a).map(|(v, w)| v * w).sum::<f32>()));
        }
        self.out.forward_vec(&pooled)
    }
}

#[derive(Debug)]
struct IstftDecoder {
    stem: CausalConv1d,
    slow: Vec<ConvNeXt>,
    slow_norm: ChannelNorm,
    up: CausalConvTranspose1d,
    fast: Vec<ConvNeXt>,
    norm: ChannelNorm,
    head: Linear,
    istft: CausalIstft,
}

impl IstftDecoder {
    fn load(w: &Weights, cfg: &Config, l: &mut StateLayout) -> Result<Self> {
        let width = cfg.decoder_channels;
        let up = cfg.hop / cfg.istft_hop;
        let stem = CausalConv1d::load(w, "decoder.stem.conv", (1, 1), false, l)?;
        let slow = dilations(cfg.decoder_blocks)
            .enumerate()
            .map(|(i, d)| ConvNeXt::load(w, &format!("decoder.slow.{i}"), width, d, l))
            .collect::<Result<Vec<_>>>()?;
        let slow_norm = ChannelNorm::load(w, "decoder.slow_norm", width)?;
        let up = CausalConvTranspose1d::load(w, "decoder.up.conv", up, l)?;
        let fast = [1, 2]
            .iter()
            .enumerate()
            .map(|(i, &d)| ConvNeXt::load(w, &format!("decoder.fast.{i}"), width / 2, d, l))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            stem,
            slow,
            slow_norm,
            up,
            fast,
            norm: ChannelNorm::load(w, "decoder.norm", width / 2)?,
            head: Linear::load(w, "decoder.head")?,
            istft: CausalIstft::new(cfg.istft_n_fft, cfg.istft_hop, l)?,
        })
    }

    fn condition(&self, spk: &[f32]) -> Vec<Option<(Vec<f32>, Vec<f32>)>> {
        self.slow
            .iter()
            .chain(&self.fast)
            .map(|b| b.condition(spk))
            .collect()
    }

    fn forward(
        &self,
        x: &Tensor,
        cond: &[Option<(Vec<f32>, Vec<f32>)>],
        s: &mut States,
    ) -> Result<Vec<f32>> {
        let mut x = self.stem.forward(x, s)?;
        let mut films = cond.iter();
        for block in &self.slow {
            x = block.forward(&x, films.next().and_then(Option::as_ref), s)?;
        }
        self.slow_norm.forward_inplace(&mut x);
        x = self.up.forward(&x, s)?;
        for block in &self.fast {
            x = block.forward(&x, films.next().and_then(Option::as_ref), s)?;
        }
        self.norm.forward_inplace(&mut x);
        self.istft.forward(&self.head.forward(&x), s)
    }
}

// ---------------------------------------------------------------- model
#[derive(Debug)]
enum Encoder {
    V1(V1Encoder),
    V2(V2Encoder),
}

impl Encoder {
    fn forward(&self, wav: &Tensor, s: &mut States) -> Result<Tensor> {
        match self {
            Self::V1(e) => e.forward(wav, s),
            Self::V2(e) => e.forward(wav, s),
        }
    }
}

#[derive(Debug)]
enum Pooling {
    V1(AttentionPooling),
    V2(MultiQueryPooling),
}

#[derive(Debug)]
enum Decoder {
    V1(V1Decoder),
    V2(IstftDecoder),
}

/// Speaker conditioning precomputed once per stream.
#[derive(Clone, Debug)]
enum Condition {
    V1(Vec<(Vec<f32>, Vec<f32>)>),
    V2(Vec<Option<(Vec<f32>, Vec<f32>)>>),
}

/// A loaded StreamVC generator.
#[derive(Debug)]
pub struct Model {
    pub config: Config,
    content: Encoder,
    content_layout: StateLayout,
    speaker: Encoder,
    speaker_layout: StateLayout,
    pooling: Pooling,
    decoder: Decoder,
    decoder_layout: StateLayout,
    pitch: Pitch,
}

/// One conversion stream: layer histories, f0 statistics, speaker condition.
#[derive(Clone, Debug)]
pub struct Stream {
    content: States,
    decoder: States,
    pitch: PitchState,
    condition: Condition,
    whitening: Whitening,
    pub speaker: Vec<f32>,
}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        let weights = Weights::load(path)?;
        Self::from_weights(&weights)
    }

    pub fn from_weights(w: &Weights) -> Result<Self> {
        let cfg = w.config.clone().context(
            "no streamvc_config metadata: export the checkpoint with \
             `python convert.py --ckpt X.ckpt --export_safetensors model.safetensors`",
        )?;
        if cfg.hop != 320 {
            bail!("unsupported hop {}", cfg.hop);
        }
        let (mut cl, mut sl, mut dl) = (
            StateLayout::default(),
            StateLayout::default(),
            StateLayout::default(),
        );
        let (content, speaker, pooling, decoder) = match cfg.architecture.as_str() {
            "v1" => (
                Encoder::V1(V1Encoder::load(w, "content_encoder", &mut cl)?),
                Encoder::V1(V1Encoder::load(w, "speaker_encoder", &mut sl)?),
                Pooling::V1(AttentionPooling {
                    query: w.vec("speaker_pool.query", cfg.speaker_dim)?,
                    key: Linear::load(w, "speaker_pool.key")?,
                }),
                Decoder::V1(V1Decoder::load(w, &mut dl)?),
            ),
            "v2" => {
                let (shape, queries) = w.get("speaker_pool.queries")?;
                (
                    Encoder::V2(V2Encoder::load(
                        w,
                        "content_encoder",
                        cfg.content_channels,
                        cfg.encoder_blocks,
                        &mut cl,
                    )?),
                    Encoder::V2(V2Encoder::load(
                        w,
                        "speaker_encoder",
                        cfg.speaker_channels,
                        (cfg.encoder_blocks / 2).max(2),
                        &mut sl,
                    )?),
                    Pooling::V2(MultiQueryPooling {
                        heads: shape.first().copied().unwrap_or(1),
                        queries,
                        key: Linear::load(w, "speaker_pool.key")?,
                        out: Linear::load(w, "speaker_pool.out")?,
                    }),
                    Decoder::V2(IstftDecoder::load(w, &cfg, &mut dl)?),
                )
            }
            other => bail!("unknown architecture {other:?}"),
        };
        let pitch = Pitch::new(cfg.sample_rate, cfg.hop);
        Ok(Self {
            config: cfg,
            content,
            content_layout: cl,
            speaker,
            speaker_layout: sl,
            pooling,
            decoder,
            decoder_layout: dl,
            pitch,
        })
    }

    pub const fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    pub const fn hop(&self) -> usize {
        self.config.hop
    }

    /// Output samples lag the input by this many samples.
    pub const fn delay(&self) -> usize {
        self.config.lookahead * self.config.hop
    }

    /// Architectural latency: one frame + lookahead (60 ms).
    #[allow(clippy::cast_precision_loss)]
    pub fn latency_ms(&self) -> f32 {
        1000.0 * (self.config.hop * (1 + self.config.lookahead)) as f32
            / self.config.sample_rate as f32
    }

    /// Reference speech (model rate) -> speaker embedding. Uses whole frames;
    /// shorter than one frame is zero-padded.
    pub fn speaker_embedding(&self, reference: &[f32]) -> Result<Vec<f32>> {
        let hop = self.hop();
        let len = (reference.len() / hop * hop).max(hop);
        let mut wav = reference[..reference.len().min(len)].to_vec();
        wav.resize(len, 0.0);
        let mut states = self.speaker_layout.fresh();
        let h = self
            .speaker
            .forward(&Tensor::from_vec(1, len, wav), &mut states)?;
        Ok(match &self.pooling {
            Pooling::V1(p) => p.forward(&h),
            Pooling::V2(p) => p.forward(&h),
        })
    }

    fn condition(&self, speaker: &[f32]) -> Condition {
        match &self.decoder {
            Decoder::V1(d) => Condition::V1(d.condition(speaker)),
            Decoder::V2(d) => Condition::V2(d.condition(speaker)),
        }
    }

    /// Switch the target voice of a running stream (takes effect with the
    /// next chunk; the layer histories are kept, so there is no gap).
    pub fn set_speaker(&self, stream: &mut Stream, speaker: Vec<f32>) {
        stream.condition = self.condition(&speaker);
        stream.speaker = speaker;
    }

    pub fn new_stream(&self, speaker: Vec<f32>, whitening: Whitening) -> Stream {
        let condition = self.condition(&speaker);
        Stream {
            content: self.content_layout.fresh(),
            decoder: self.decoder_layout.fresh(),
            pitch: self.pitch.fresh_state(),
            condition,
            whitening,
            speaker,
        }
    }

    /// Content latent (content_dim, frames) of a chunk; exposed for tests.
    pub fn content_latent(&self, chunk: &[f32], stream: &mut Stream) -> Result<Tensor> {
        self.content.forward(
            &Tensor::from_vec(1, chunk.len(), chunk.to_vec()),
            &mut stream.content,
        )
    }

    /// f0 / energy features of a chunk; exposed for tests.
    pub fn pitch_features(&self, chunk: &[f32], stream: &mut Stream) -> Tensor {
        self.pitch
            .forward(chunk, &mut stream.pitch, stream.whitening)
    }

    /// Convert one chunk (a multiple of 320 samples at the model rate).
    /// The output has the same length and lags by [`Self::delay`] samples.
    pub fn process(&self, chunk: &[f32], stream: &mut Stream) -> Result<Vec<f32>> {
        if !chunk.len().is_multiple_of(self.hop()) {
            bail!(
                "chunk of {} samples is not a multiple of {}",
                chunk.len(),
                self.hop()
            );
        }
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        let latent = self.content_latent(chunk, stream)?;
        let x = if self.config.use_f0 {
            let feats = self.pitch_features(chunk, stream);
            debug_assert_eq!(feats.c, NUM_FEATURES);
            latent.cat_channels(&feats)
        } else {
            latent
        };
        match (&self.decoder, &stream.condition) {
            (Decoder::V1(d), Condition::V1(c)) => d.forward(&x, c, &mut stream.decoder),
            (Decoder::V2(d), Condition::V2(c)) => d.forward(&x, c, &mut stream.decoder),
            _ => bail!("stream does not belong to this model"),
        }
    }
}
