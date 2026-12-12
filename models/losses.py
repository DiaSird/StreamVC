"""Losses of the SoundStream recipe (adversarial, feature, reconstruction).

* Adversarial: hinge loss on every discriminator output.
* Feature: L1 distance between discriminator feature maps of real and
  generated audio, each normalized by the mean magnitude of the real map.
* Reconstruction: multi-scale mel-spectral loss, for window sizes
  s = 2^6 .. 2^11: L1 on the mel magnitudes plus alpha_s * L2 on the log mel
  magnitudes with alpha_s = sqrt(s / 2) (SoundStream Eq. 5). Means are used
  instead of sums, which keeps the paper's relative weights per term but
  makes the scale independent of the batch shape.

All spectral math runs in float32 (autocast is turned off).
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn


@lru_cache(maxsize=16)
def mel_filterbank(n_fft: int, n_mels: int, sample_rate: int) -> torch.Tensor:
    """HTK-style triangular mel filters, (n_mels, n_fft // 2 + 1)."""

    def hz_to_mel(f):
        return 2595.0 * math.log10(1.0 + f / 700.0)

    mels = torch.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2), n_mels + 2)
    hz = 700.0 * (10 ** (mels / 2595.0) - 1.0)
    freqs = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)

    lower, centre, upper = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    up = (freqs - lower) / (centre - lower).clamp_min(1e-5)
    down = (upper - freqs) / (upper - centre).clamp_min(1e-5)

    return torch.clamp(torch.minimum(up, down), min=0.0)


class MultiScaleMelLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        min_exp: int = 6,
        max_exp: int = 11,
        n_mels: int = 64,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.sizes = [2**e for e in range(min_exp, max_exp + 1)]
        self.n_mels = n_mels

    def mel(self, wav: torch.Tensor, n_fft: int) -> torch.Tensor:
        window = torch.hann_window(n_fft, device=wav.device)
        spec = torch.stft(
            wav, n_fft, n_fft // 4, window=window, return_complex=True
        ).abs()

        # Small windows have few frequency bins: fewer mel bands than bins.
        n_mels = min(self.n_mels, n_fft // 4)
        fb = mel_filterbank(n_fft, n_mels, self.sample_rate).to(wav.device)

        return fb @ spec  # (B, n_mels, T)

    def forward(self, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        with torch.autocast(fake.device.type, enabled=False):
            fake, real = fake.float(), real.float()
            total = fake.new_zeros(())

            for n_fft in self.sizes:
                a, b = self.mel(fake, n_fft), self.mel(real, n_fft)
                l1 = (a - b).abs().mean()
                log_l2 = (
                    (torch.log(a + 1e-5) - torch.log(b + 1e-5))
                    .square()
                    .mean(1)
                    .sqrt()
                    .mean()
                )
                total = total + l1 + math.sqrt(n_fft / 2) * log_l2

            return total / len(self.sizes)


def discriminator_loss(real_outs, fake_outs) -> torch.Tensor:
    loss = real_outs[0][0].new_zeros((), dtype=torch.float32)
    for (real, _), (fake, _) in zip(real_outs, fake_outs):
        loss = loss + F.relu(1 - real.float()).mean() + F.relu(1 + fake.float()).mean()
    return loss / len(real_outs)


def generator_losses(real_outs, fake_outs) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (adversarial loss, feature loss)."""
    adv = fake_outs[0][0].new_zeros((), dtype=torch.float32)
    feat, n_feat = adv.clone(), 0

    for (_, real_feats), (fake, fake_feats) in zip(real_outs, fake_outs):
        adv = adv + F.relu(1 - fake.float()).mean()
        for r, f in zip(real_feats, fake_feats):
            r = r.detach().float()
            feat = feat + (r - f.float()).abs().mean() / r.abs().mean().clamp_min(1e-5)
            n_feat += 1

    return adv / len(fake_outs), feat / max(n_feat, 1)
