//! Loading of `convert.py --export_safetensors` files: fp32 tensors + config.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

/// Model configuration written by the Python exporter (`streamvc_config`).
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    #[serde(default = "default_arch")]
    pub architecture: String,
    pub content_channels: usize,
    #[serde(default = "d64")]
    pub content_dim: usize,
    pub speaker_channels: usize,
    #[serde(default = "d64")]
    pub speaker_dim: usize,
    pub decoder_channels: usize,
    #[serde(default = "d2")]
    pub lookahead: usize,
    #[serde(default = "yes")]
    pub use_f0: bool,
    #[serde(default = "d16000")]
    pub sample_rate: u32,
    #[serde(default = "d320")]
    pub hop: usize,
    #[serde(default = "d6")]
    pub encoder_blocks: usize,
    #[serde(default = "d8")]
    pub decoder_blocks: usize,
    #[serde(default = "d4")]
    pub speaker_heads: usize,
    #[serde(default = "d320")]
    pub istft_n_fft: usize,
    #[serde(default = "d80")]
    pub istft_hop: usize,
}

fn default_arch() -> String {
    "v1".to_owned()
}
const fn d64() -> usize {
    64
}
const fn d2() -> usize {
    2
}
const fn yes() -> bool {
    true
}
const fn d16000() -> u32 {
    16000
}
const fn d320() -> usize {
    320
}
const fn d6() -> usize {
    6
}
const fn d8() -> usize {
    8
}
const fn d4() -> usize {
    4
}
const fn d80() -> usize {
    80
}

/// All tensors of a file, converted to f32.
#[derive(Debug, Default)]
pub struct Weights {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    pub config: Option<Config>,
}

impl Weights {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_bytes(&bytes).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (_, meta) = SafeTensors::read_metadata(bytes)?;
        let config = meta
            .metadata()
            .as_ref()
            .and_then(|m| m.get("streamvc_config"))
            .map(|s| serde_json::from_str::<Config>(s))
            .transpose()
            .context("streamvc_config metadata")?;
        let st = SafeTensors::deserialize(bytes)?;
        let mut tensors = HashMap::new();
        for (name, view) in st.tensors() {
            if view.dtype() != Dtype::F32 {
                bail!("{name}: dtype {:?}, expected F32", view.dtype());
            }
            let data = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            tensors.insert(name, (view.shape().to_vec(), data));
        }
        Ok(Self { tensors, config })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// (shape, data) of a tensor.
    pub fn get(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .with_context(|| format!("missing tensor {name}"))
    }

    /// A tensor that must hold exactly `len` values.
    pub fn vec(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let (_, data) = self.get(name)?;
        if data.len() != len {
            bail!("{name}: {} values, expected {len}", data.len());
        }
        Ok(data)
    }
}
