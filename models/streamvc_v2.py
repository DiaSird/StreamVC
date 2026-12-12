"""StreamVC-v2 building blocks: causal ConvNeXt encoders and an iSTFT decoder.

`StreamVC(architecture="v2")` swaps the three SoundStream networks of the
paper for frame-rate networks. The interface, the 20 ms frame, the HuBERT
pseudo-label training, the f0 / energy features and the 60 ms architectural
latency stay the same; only the cost per frame and the vocoder change.

* Encoders (content and speaker): a strided causal convolution stem takes the
  waveform to 200 Hz (strides 5, 4, 4) and then to 50 Hz (stride 4), with
  causal ConvNeXt blocks at both rates (depthwise conv k7, dilations
  1, 2, 4, ...; LayerNorm over channels; 4x MLP; layer scale). The SoundStream
  encoder of v1 runs residual units at 16 kHz; v2 does almost all of its work
  at 50 Hz.
* Speaker pooling: attention pooling with several learnable queries (heads),
  concatenated and projected, instead of one query.
* Decoder (Vocos-style): causal ConvNeXt blocks at 50 Hz, conditioned on the
  speaker by FiLM after every LayerNorm, an upsampling to 200 Hz, two more
  blocks, then a linear head that predicts log-magnitude and phase of a short
  STFT (n_fft 320, hop 80) and a causal inverse STFT.

`CausalISTFT` is an overlap-add like `CausalConvTranspose1d`: frame k is
placed at samples [k * hop, k * hop + n_fft), the first `hop` samples of each
block are final, and the rest is carried to the next chunk while streaming.
Output sample n therefore depends on frames <= n // hop only; the decoder
learns to use the 2-frame lookahead budget for the overlap (see
StreamVC.latency_ms), so the latency is the paper's 60 ms.

No normalization is computed over time (no BatchNorm / GroupNorm / GRN), so
every block gives the same output offline and chunk by chunk.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from models.streaming import CausalConv1d, CausalConvTranspose1d, StreamingModule


class ChannelNorm(nn.LayerNorm):
    """LayerNorm over the channels of a (B, C, T) tensor (per frame: streamable)."""

    def forward(
        self, input: torch.Tensor
    ) -> torch.Tensor:  # noqa: A002 - LayerNorm's name
        return super().forward(input.transpose(1, 2)).transpose(1, 2)


class ConvNeXtBlock(nn.Module):
    """Causal ConvNeXt block, optionally conditioned on a speaker vector by FiLM."""

    def __init__(
        self, dim: int, dilation: int = 1, cond_dim: int = 0, mult: int = 4
    ) -> None:
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, 7, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.film = nn.Linear(cond_dim, 2 * dim) if cond_dim else None
        if self.film is not None:  # start as the identity
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.pw1 = nn.Linear(dim, mult * dim)
        self.pw2 = nn.Linear(mult * dim, dim)
        self.scale = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.norm(self.dwconv(x).transpose(1, 2))  # (B, T, C)
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond)[:, None].chunk(2, dim=-1)
            h = h * (1 + gamma) + beta
        h = self.pw2(F.gelu(self.pw1(h))) * self.scale
        return x + h.transpose(1, 2)


def _dilations(n: int) -> list[int]:
    return [(1, 2, 4)[i % 3] for i in range(n)]


class ConvNeXtEncoder(nn.Module):
    """(B, L) waveform -> (B, dim, L / 320) with causal ConvNeXt blocks at 200 / 50 Hz."""

    def __init__(self, width: int, dim: int, blocks: int = 6) -> None:
        super().__init__()
        w = width
        self.stem = nn.ModuleList(
            [
                CausalConv1d(1, w // 8, 10, 5),  # 3.2 kHz
                CausalConv1d(w // 8, w // 4, 8, 4),  # 800 Hz
                CausalConv1d(w // 4, w // 2, 8, 4),  # 200 Hz
            ]
        )
        self.fast = nn.ModuleList(ConvNeXtBlock(w // 2, d) for d in (1, 2))
        self.fast_norm = ChannelNorm(w // 2)
        self.down = CausalConv1d(w // 2, w, 8, 4)  # 50 Hz
        self.slow = nn.ModuleList(ConvNeXtBlock(w, d) for d in _dilations(blocks))
        self.norm = ChannelNorm(w)
        self.head = nn.Conv1d(w, dim, 1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = wav[:, None]
        for conv in self.stem:
            x = F.gelu(conv(x))
        for block in self.fast:
            x = block(x)
        x = self.down(self.fast_norm(x))
        for block in self.slow:
            x = block(x)
        return self.head(self.norm(x))


class MultiQueryPooling(nn.Module):
    """Attention pooling over time with `heads` learnable queries -> (B, dim)."""

    def __init__(self, dim: int, heads: int = 4) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(heads, dim) / dim**0.5)
        self.key = nn.Linear(dim, dim)
        self.out = nn.Linear(heads * dim, dim)

    def forward(
        self, h: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """h (B, D, T), mask (B, T) True = valid."""
        h = h.transpose(1, 2)  # (B, T, D)
        scores = self.key(h) @ self.queries.T / h.shape[-1] ** 0.5  # (B, T, H)
        if mask is not None:
            scores = scores.masked_fill(~mask[..., None], float("-inf"))
        pooled = scores.softmax(1).transpose(1, 2) @ h  # (B, H, D)
        return self.out(pooled.flatten(1))


class CausalISTFT(StreamingModule):
    """Inverse STFT by causal overlap-add: (B, n_fft // 2 + 1, K) complex -> (B, K * hop)."""

    window: torch.Tensor

    def __init__(self, n_fft: int = 320, hop: int = 80) -> None:
        super().__init__()
        if n_fft % hop:
            raise ValueError("n_fft must be a multiple of the hop")
        self.n_fft, self.hop = n_fft, hop
        # Periodic Hann windows overlapping n_fft / hop times sum to n_fft / (2 hop).
        window = torch.hann_window(n_fft) * (2 * hop / n_fft)
        self.register_buffer("window", window, persistent=False)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        frames = torch.fft.irfft(spec, n=self.n_fft, dim=1) * self.window[:, None]
        k = frames.shape[-1]
        y = F.fold(
            frames,
            output_size=(1, (k - 1) * self.hop + self.n_fft),
            kernel_size=(1, self.n_fft),
            stride=(1, self.hop),
        )[
            :, 0, 0
        ]  # (B, (K - 1) * hop + n_fft)
        tail = self.n_fft - self.hop
        if self.is_streaming:
            if self.state is not None:
                y = torch.cat([y[:, :tail] + self.state, y[:, tail:]], -1)
            self.state = y[:, -tail:]
        return y[:, :-tail]


class ISTFTDecoder(nn.Module):
    """(B, in_dim, T) features + (B, cond_dim) speaker -> (B, T * 320) waveform."""

    def __init__(
        self,
        width: int,
        in_dim: int,
        cond_dim: int,
        blocks: int = 8,
        n_fft: int = 320,
        hop: int = 80,
        frame_hop: int = 320,
    ) -> None:
        super().__init__()
        if frame_hop % hop:
            raise ValueError("the iSTFT hop must divide the 20 ms frame")
        w, up = width, frame_hop // hop
        self.stem = CausalConv1d(in_dim, w, 3)
        self.slow = nn.ModuleList(
            ConvNeXtBlock(w, d, cond_dim) for d in _dilations(blocks)
        )
        self.slow_norm = ChannelNorm(w)
        self.up = CausalConvTranspose1d(w, w // 2, 2 * up, up)
        self.fast = nn.ModuleList(ConvNeXtBlock(w // 2, d, cond_dim) for d in (1, 2))
        self.norm = ChannelNorm(w // 2)
        self.bins = n_fft // 2 + 1
        self.head = nn.Conv1d(w // 2, 2 * self.bins, 1)
        self.istft = CausalISTFT(n_fft, hop)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for block in self.slow:
            x = block(x, cond)

        x = self.up(self.slow_norm(x))
        for block in self.fast:
            x = block(x, cond)

        log_mag, phase = self.head(self.norm(x)).chunk(2, dim=1)

        # cuFFT has no bf16 and fp16 needs power-of-2 sizes: synthesize in fp32.
        with torch.autocast(x.device.type, enabled=False):
            mag = torch.exp(log_mag.float().clamp(max=math.log(100.0)))
            phase = phase.float()
            spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
            return self.istft(spec)
