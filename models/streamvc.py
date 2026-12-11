"""StreamVC generator: content encoder, speaker encoder, f0/energy, decoder.

Paper: Yang et al., "StreamVC: Real-Time Low-Latency Voice Conversion"
(ICASSP 2024, arXiv:2401.03078). All networks follow the SoundStream
encoder / decoder (Zeghidour et al. 2021, Fig. 3):

    encoder: CausalConv(k7, C) -> 4 x [3 residual units (dilation 1, 3, 9)
             -> strided conv (k = 2s)] with channels 2C, 4C, 8C, 16C and strides
             2, 4, 5, 8 (x320 = 20 ms at 16 kHz) -> CausalConv(k3, D)
    decoder: CausalConv(k7, 16C) -> 4 x [transposed conv (k = 2s) -> 3 residual
             units, each followed by FiLM] with channels 8C, 4C, 2C, C and
             strides 8, 5, 4, 2 -> CausalConv(k7, 1)

* Content encoder: C = 64, D = 64. Its output (before the LayerNorm and the
  projection to the 100 HuBERT pseudo-label classes) is the soft speech unit
  latent fed to the decoder, with the gradient stopped (paper 2.3.1).
* Speaker encoder: C = 32, D = 64, then learnable attention pooling with a
  single learnable query (paper 2.2.2) -> one embedding per utterance.
* Decoder: C = 40, input = content latent (64) + f0/energy features (10),
  conditioned on the speaker embedding by FiLM between residual units.

`architecture="v2"` (StreamVC-v2, models/streamvc_v2.py) replaces the three
SoundStream networks with causal ConvNeXt encoders and a Vocos-style iSTFT
decoder at the same interface and latency.

Everything is causal. With `models.streaming.streaming(model)` the content
encoder, the f0 features and the decoder run 20 ms chunk by chunk and give
the same output as one offline pass (see tests/test_model.py).
"""

from __future__ import annotations

from typing import TypeVar

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from models.pitch import NUM_FEATURES, PitchEnergy
from models.streaming import CausalConv1d, CausalConvTranspose1d
from models.streamvc_v2 import ConvNeXtEncoder, ISTFTDecoder, MultiQueryPooling

STRIDES = (2, 4, 5, 8)
HOP = 320  # product of STRIDES


_Causal = TypeVar("_Causal", CausalConv1d, CausalConvTranspose1d)


def _wn(module: _Causal, enabled: bool) -> _Causal:
    """Weight normalization on the inner conv of a causal conv wrapper."""
    if enabled:
        weight_norm(module.conv)  # registers the parametrization in place
    return module


class FiLM(nn.Module):
    """x * (1 + gamma(c)) + beta(c), with two linear layers of the speaker latent."""

    def __init__(self, channels: int, cond_dim: int) -> None:
        super().__init__()
        self.gamma = nn.Linear(cond_dim, channels)
        self.beta = nn.Linear(cond_dim, channels)
        for layer in (self.gamma, self.beta):  # start as the identity
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return x * (1 + self.gamma(cond)[..., None]) + self.beta(cond)[..., None]


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int, wn: bool) -> None:
        super().__init__()
        self.conv1 = _wn(CausalConv1d(channels, channels, 7, dilation=dilation), wn)
        self.conv2 = _wn(CausalConv1d(channels, channels, 1), wn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.elu(self.conv1(F.elu(x))))


class EncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, wn: bool) -> None:
        super().__init__()
        self.units = nn.Sequential(*(ResidualUnit(in_ch, d, wn) for d in (1, 3, 9)))
        self.down = _wn(CausalConv1d(in_ch, out_ch, 2 * stride, stride), wn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.elu(self.units(x)))


class Encoder(nn.Module):
    """SoundStream encoder: (B, L) waveform -> (B, D, L / 320)."""

    def __init__(self, channels: int, dim: int, wn: bool = True) -> None:
        super().__init__()
        c = channels
        self.stem = _wn(CausalConv1d(1, c, 7), wn)
        mults = (1, 2, 4, 8, 16)
        self.blocks = nn.Sequential(
            *(
                EncoderBlock(c * mults[i], c * mults[i + 1], s, wn)
                for i, s in enumerate(STRIDES)
            )
        )
        self.head = _wn(CausalConv1d(16 * c, dim, 3), wn)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.head(F.elu(self.blocks(self.stem(wav[:, None]))))


class DecoderBlock(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, cond_dim: int, wn: bool
    ) -> None:
        super().__init__()
        self.up = _wn(CausalConvTranspose1d(in_ch, out_ch, 2 * stride, stride), wn)
        self.units = nn.ModuleList(ResidualUnit(out_ch, d, wn) for d in (1, 3, 9))
        self.films = nn.ModuleList(FiLM(out_ch, cond_dim) for _ in range(3))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.up(F.elu(x))
        for unit, film in zip(self.units, self.films):
            x = film(unit(x), cond)
        return x


class Decoder(nn.Module):
    """SoundStream decoder with FiLM: (B, in_dim, T) + (B, cond) -> (B, T * 320)."""

    def __init__(
        self, channels: int, in_dim: int, cond_dim: int, wn: bool = True
    ) -> None:
        super().__init__()
        c = channels
        self.stem = _wn(CausalConv1d(in_dim, 16 * c, 7), wn)
        mults = (16, 8, 4, 2, 1)
        self.blocks = nn.ModuleList(
            DecoderBlock(c * mults[i], c * mults[i + 1], s, cond_dim, wn)
            for i, s in enumerate(reversed(STRIDES))
        )
        self.head = _wn(CausalConv1d(c, 1, 7), wn)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for block in self.blocks:
            x = block(x, cond)
        return torch.tanh(self.head(F.elu(x)))[:, 0]


class AttentionPooling(nn.Module):
    """Weighted average over time; weights from attention with one learnable query."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) / dim**0.5)
        self.key = nn.Linear(dim, dim)

    def forward(
        self, h: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """h (B, D, T), mask (B, T) True = valid -> (B, D)."""
        h = h.transpose(1, 2)
        scores = self.key(h) @ self.query / h.shape[-1] ** 0.5  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        return (scores.softmax(-1)[..., None] * h).sum(1)


class StreamVC(nn.Module):
    """
    Args:
        content_channels / content_dim: Content encoder C and D (paper: 64 / 64).
        speaker_channels / speaker_dim: Speaker encoder C and D (paper: 32 / 64).
        decoder_channels: Decoder C (paper: 40).
        num_units: Pseudo-label classes (k-means clusters, paper: 100).
        lookahead: Output frame t reconstructs input frame t - lookahead
            (paper: 2 frames; with the 3-frame f0 window -> 60 ms latency).
        use_f0: Feed the f0 / energy features (paper ablation: on).
        weight_norm: Weight normalization on all convolutions (v1 only).
        architecture: "v1" = paper (SoundStream networks); "v2" = causal
            ConvNeXt encoders + iSTFT decoder (models/streamvc_v2.py). For v2
            the *_channels arguments are the widths at 50 Hz (e.g. 256 / 128
            / 384).
        encoder_blocks / decoder_blocks: v2 ConvNeXt blocks at 50 Hz.
        speaker_heads: v2 attention pooling queries.
        istft_n_fft / istft_hop: v2 synthesis STFT (hop must divide 320).
    """

    def __init__(
        self,
        content_channels: int = 64,
        content_dim: int = 64,
        speaker_channels: int = 32,
        speaker_dim: int = 64,
        decoder_channels: int = 40,
        num_units: int = 100,
        lookahead: int = 2,
        use_f0: bool = True,
        weight_norm: bool = True,
        sample_rate: int = 16000,
        architecture: str = "v1",
        encoder_blocks: int = 6,
        decoder_blocks: int = 8,
        speaker_heads: int = 4,
        istft_n_fft: int = 320,
        istft_hop: int = 80,
    ) -> None:
        super().__init__()
        if architecture not in ("v1", "v2"):
            raise ValueError(f"architecture must be 'v1' or 'v2', not {architecture!r}")
        self.architecture = architecture
        self.hop = HOP
        self.lookahead = lookahead
        self.sample_rate = sample_rate
        self.use_f0 = use_f0
        # Registration order = parameter order (kept as in v1 so that optimizer
        # states of older checkpoints still line up when resuming).
        v1 = architecture == "v1"
        if not v1 and istft_n_fft - istft_hop > lookahead * HOP:
            raise ValueError("the iSTFT overlap must fit in the lookahead")
        self.content_encoder = (
            Encoder(content_channels, content_dim, weight_norm)
            if v1
            else ConvNeXtEncoder(content_channels, content_dim, encoder_blocks)
        )
        self.content_norm = nn.LayerNorm(content_dim)
        self.content_head = nn.Linear(content_dim, num_units)
        self.speaker_encoder = (
            Encoder(speaker_channels, speaker_dim, weight_norm)
            if v1
            else ConvNeXtEncoder(
                speaker_channels, speaker_dim, max(2, encoder_blocks // 2)
            )
        )
        self.speaker_pool = (
            AttentionPooling(speaker_dim)
            if v1
            else MultiQueryPooling(speaker_dim, speaker_heads)
        )

        self.pitch = PitchEnergy(sample_rate, HOP)
        in_dim = content_dim + (NUM_FEATURES if use_f0 else 0)

        self.decoder = (
            Decoder(decoder_channels, in_dim, speaker_dim, weight_norm)
            if v1
            else ISTFTDecoder(
                decoder_channels,
                in_dim,
                speaker_dim,
                decoder_blocks,
                istft_n_fft,
                istft_hop,
                HOP,
            )
        )

    @property
    def latency_ms(self) -> float:
        """Architectural latency: one frame plus the lookahead (paper: 60 ms).

        v2 spends part of the lookahead on the iSTFT overlap, so it is the same.
        """
        return 1000 * self.hop * (1 + self.lookahead) / self.sample_rate

    def speaker_embedding(
        self, ref: torch.Tensor, ref_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Reference waveform (B, L) -> (B, speaker_dim). Not streamed (computed once)."""
        h = self.speaker_encoder(ref)
        mask = None
        if ref_lengths is not None:
            frames = (ref_lengths // self.hop).clamp_min(1)
            mask = torch.arange(h.shape[-1], device=h.device)[None] < frames[:, None]
        return self.speaker_pool(h, mask)

    def content(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """wav (B, L) -> latent (B, D, T), pseudo-label logits (B, T, num_units)."""
        latent = self.content_encoder(wav)
        logits = self.content_head(self.content_norm(latent.transpose(1, 2)))
        return latent, logits

    def decode(
        self,
        wav: torch.Tensor,
        latent: torch.Tensor,
        speaker: torch.Tensor,
        whitening: str = "utterance",
    ) -> torch.Tensor:
        x = latent.detach()  # no gradient from the decoder into the content encoder
        if self.use_f0:
            x = torch.cat([x, self.pitch(wav, whitening).to(x.dtype)], dim=1)
        return self.decoder(x, speaker)

    def forward(
        self,
        wav: torch.Tensor,
        speaker: torch.Tensor,
        whitening: str = "utterance",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Source wav (B, L), L a multiple of 320 -> (output (B, L), logits (B, T, K)).

        output[t] corresponds to wav[t - lookahead * 320].
        """
        latent, logits = self.content(wav)
        return self.decode(wav, latent, speaker, whitening), logits

    @torch.no_grad()
    def convert(
        self, wav: torch.Tensor, speaker: torch.Tensor, whitening: str = "utterance"
    ) -> torch.Tensor:
        """Offline conversion of a whole (B, L) waveform, time-aligned to the input."""
        length = wav.shape[-1]
        delay = self.lookahead * self.hop
        total = -(-(length + delay) // self.hop) * self.hop
        out, _ = self(F.pad(wav, (0, total - length)), speaker, whitening)
        return out[..., delay : delay + length]
