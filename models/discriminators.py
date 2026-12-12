"""Discriminators of the SoundStream training recipe (paper 2.3.2 -> [15, 16, 19]).

* `WaveDiscriminator`: MelGAN multi-scale waveform discriminator (3 scales:
  the signal, and 2x / 4x average-pooled versions).
* `STFTDiscriminator`: 2D convolutions over the complex STFT (real and
  imaginary parts as channels), as in SoundStream; run at several
  resolutions (`MultiScaleSTFTDiscriminator`).

StreamVC-v2 configs use the HiFi-GAN / Vocos pair instead:

* `MultiPeriodDiscriminator` (HiFi-GAN): the waveform reshaped to
  (length / p, p) for prime periods p, 2D convolutions along time; it sees
  the periodic structure of voiced speech.
* `MultiResolutionDiscriminator` (UnivNet / Vocos): 2D convolutions over
  log-magnitude spectrograms at several resolutions.

Each discriminator returns a list of (logits, [feature maps]) per scale.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


class _WaveScale(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        c = channels
        self.layers = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(1, c, 15, padding=7)),
                weight_norm(nn.Conv1d(c, 4 * c, 41, 4, padding=20, groups=4)),
                weight_norm(nn.Conv1d(4 * c, 16 * c, 41, 4, padding=20, groups=16)),
                weight_norm(nn.Conv1d(16 * c, 64 * c, 41, 4, padding=20, groups=64)),
                weight_norm(nn.Conv1d(64 * c, 64 * c, 41, 4, padding=20, groups=256)),
                weight_norm(nn.Conv1d(64 * c, 64 * c, 5, padding=2)),
            ]
        )
        self.out = weight_norm(nn.Conv1d(64 * c, 1, 3, padding=1))

    def forward(self, x: torch.Tensor):
        feats = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.2)
            feats.append(x)
        return self.out(x), feats


class WaveDiscriminator(nn.Module):
    def __init__(self, num_scales: int = 3, channels: int = 16) -> None:
        super().__init__()
        self.scales = nn.ModuleList(_WaveScale(channels) for _ in range(num_scales))

    def forward(self, wav: torch.Tensor):
        x = wav[:, None]
        outs = []
        for i, scale in enumerate(self.scales):
            if i:
                x = F.avg_pool1d(x, 4, 2, padding=1, count_include_pad=False)
            outs.append(scale(x))
        return outs


class STFTDiscriminator(nn.Module):
    """SoundStream STFT discriminator for one resolution."""

    window: torch.Tensor

    def __init__(self, n_fft: int = 1024, hop: int = 256, channels: int = 32) -> None:
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        c = channels
        # (in, out, time stride, freq stride); kernel (3, 4) for strided layers.
        plan = [
            (c, c, 1, 2),
            (c, 2 * c, 2, 2),
            (2 * c, 2 * c, 1, 2),
            (2 * c, 4 * c, 2, 2),
            (4 * c, 4 * c, 1, 2),
            (4 * c, 8 * c, 2, 2),
        ]
        self.layers = nn.ModuleList([weight_norm(nn.Conv2d(2, c, (7, 7), padding=3))])
        for cin, cout, st, sf in plan:
            self.layers.append(
                weight_norm(nn.Conv2d(cin, cout, (3, sf + 2), (st, sf), padding=(1, 1)))
            )
        self.out = weight_norm(nn.Conv2d(8 * c, 1, (1, 3), padding=(0, 1)))

    def forward(self, wav: torch.Tensor):
        with torch.autocast(wav.device.type, enabled=False):
            spec = torch.stft(
                wav.float(),
                self.n_fft,
                self.hop,
                window=self.window,
                return_complex=True,
            )  # (B, F, T)

        x = torch.stack([spec.real, spec.imag], dim=1).transpose(2, 3)  # (B, 2, T, F)
        feats = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.2)
            feats.append(x)

        return self.out(x), feats


class MultiScaleSTFTDiscriminator(nn.Module):
    def __init__(
        self, ffts: tuple[int, ...] = (1024, 512, 256), channels: int = 32
    ) -> None:
        super().__init__()
        self.discs = nn.ModuleList(STFTDiscriminator(n, n // 4, channels) for n in ffts)

    def forward(self, wav: torch.Tensor):
        return [d(wav) for d in self.discs]


class _PeriodDiscriminator(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        chans = [1, 32, 128, 512, 1024]
        self.layers = nn.ModuleList(
            weight_norm(
                nn.Conv2d(chans[i], chans[i + 1], (5, 1), (3, 1), padding=(2, 0))
            )
            for i in range(4)
        )
        self.layers.append(weight_norm(nn.Conv2d(1024, 1024, (5, 1), padding=(2, 0))))
        self.out = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, wav: torch.Tensor):
        b, n = wav.shape
        pad = -n % self.period
        x = F.pad(wav, (0, pad), mode="reflect") if pad else wav
        x = x.view(b, 1, -1, self.period)
        feats = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            feats.append(x)
        return self.out(x), feats


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discs = nn.ModuleList(_PeriodDiscriminator(p) for p in periods)

    def forward(self, wav: torch.Tensor):
        return [d(wav) for d in self.discs]


class _ResolutionDiscriminator(nn.Module):
    window: torch.Tensor

    def __init__(self, n_fft: int, channels: int = 32) -> None:
        super().__init__()
        self.n_fft, self.hop = n_fft, n_fft // 8
        self.register_buffer("window", torch.hann_window(n_fft // 2), persistent=False)
        c = channels
        self.layers = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, c, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(c, c, (3, 9), (1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(c, c, (3, 9), (1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(c, c, (3, 9), (1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(c, c, (3, 3), padding=(1, 1))),
            ]
        )
        self.out = weight_norm(nn.Conv2d(c, 1, (3, 3), padding=(1, 1)))

    def forward(self, wav: torch.Tensor):
        with torch.autocast(wav.device.type, enabled=False):
            spec = torch.stft(
                wav.float(),
                self.n_fft,
                self.hop,
                win_length=self.n_fft // 2,
                window=self.window,
                return_complex=True,
            ).abs()
            x = torch.log(spec.clamp_min(1e-5))[:, None].transpose(2, 3)  # (B, 1, T, F)

        feats = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            feats.append(x)

        return self.out(x), feats


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self, ffts: tuple[int, ...] = (512, 1024, 2048)) -> None:
        super().__init__()
        self.discs = nn.ModuleList(_ResolutionDiscriminator(n) for n in ffts)

    def forward(self, wav: torch.Tensor):
        return [d(wav) for d in self.discs]


class Discriminators(nn.Module):
    """All discriminators; returns one flat list of (logits, features).

    v1 (paper): wave_scales=3, stft_ffts=(1024, 512, 256).
    v2: mpd_periods=(2, 3, 5, 7, 11), mrd_ffts=(512, 1024, 2048), the others off.
    """

    def __init__(
        self,
        wave_scales: int = 3,
        wave_channels: int = 16,
        stft_ffts: tuple[int, ...] = (1024, 512, 256),
        stft_channels: int = 32,
        mpd_periods: tuple[int, ...] = (),
        mrd_ffts: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.wave = (
            WaveDiscriminator(wave_scales, wave_channels) if wave_scales else None
        )
        self.stft = (
            MultiScaleSTFTDiscriminator(stft_ffts, stft_channels) if stft_ffts else None
        )
        self.mpd = MultiPeriodDiscriminator(tuple(mpd_periods)) if mpd_periods else None
        self.mrd = MultiResolutionDiscriminator(tuple(mrd_ffts)) if mrd_ffts else None
        if all(d is None for d in (self.wave, self.stft, self.mpd, self.mrd)):
            raise ValueError("no discriminator configured")

    def forward(self, wav: torch.Tensor):
        outs = []
        if self.wave is not None:
            outs += self.wave(wav)
        if self.stft is not None:
            outs += self.stft(wav)
        if self.mpd is not None:
            outs += self.mpd(wav)
        if self.mrd is not None:
            outs += self.mrd(wav)
        return outs
