"""Whitened f0 + energy side information for the decoder (paper Section 2.2.3).

For every 20 ms frame the Yin algorithm (de Cheveigné & Kawahara, 2002) is
run with three thresholds (0.05, 0.1, 0.15). Each threshold gives

* the f0 estimate, whitened (log f0 minus mean, divided by std) so that the
  decoder learns the intonation but not the source speaker's pitch range,
* the cumulative mean normalized difference (CMND) at the chosen period,
* the unvoiced (aperiodic) predicate,

which makes 9 values, plus the energy (sample variance) of the frame.

Timing (paper Section 2.4.2): the Yin window of decoder step t spans the three
frames s_{t-2}, s_{t-1}, s_t (the paper's (s_{t-1}, s_t, s_{t+1}) relative to
its centre), so the features only use samples up to the end of the current
frame, and the decoder output of step t is paired with input frame s_{t-2}.

Whitening statistics:
* "utterance": mean / std over all voiced frames (training and offline use,
  as in the paper).
* "running": cumulative mean / std over the voiced frames seen so far, which
  is what a stream can compute (paper: "running averages").
Both use a weak prior (a few frames of std `prior_std`) so a short utterance
or the start of a stream does not divide by a near-zero std.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.streaming import StreamingModule

NUM_FEATURES = 10  # 3 thresholds x (f0, CMND, unvoiced) + energy


class PitchEnergy(StreamingModule):
    """Waveform (B, L) -> features (B, 10, L / hop). No trainable parameters.

    Args:
        sample_rate: 16000 in the paper.
        hop: Frame size (320 samples = 20 ms).
        window_frames: Yin context in frames (paper: 3 -> 60 ms).
        thresholds: Yin thresholds of the difference function.
        fmin / fmax: f0 search range in Hz.
        silence_db: Windows quieter than this (RMS, dBFS) are unvoiced; Yin
            finds spurious periods in digital silence.
        prior_frames / prior_std: Prior of the whitening std (log-f0 units).
    """

    thresholds: torch.Tensor

    def __init__(
        self,
        sample_rate: int = 16000,
        hop: int = 320,
        window_frames: int = 3,
        thresholds: tuple[float, ...] = (0.05, 0.1, 0.15),
        fmin: float = 50.0,
        fmax: float = 800.0,
        silence_db: float = -60.0,
        prior_frames: float = 10.0,
        prior_std: float = 0.25,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.hop = hop
        self.window = window_frames * hop
        self.tau_max = min(int(sample_rate / fmin), self.window // 2)
        self.tau_min = max(2, int(sample_rate / fmax))
        self.integration = self.window - self.tau_max
        self.n_fft = 1 << math.ceil(math.log2(self.window + self.integration))
        self.register_buffer("thresholds", torch.tensor(thresholds), persistent=False)
        self.silence_var = 10 ** (silence_db / 10)
        self.prior_frames = prior_frames
        self.prior_var = prior_std**2

    # ------------------------------------------------------------------ yin
    def yin(self, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """frames (..., window) -> f0 (..., K), cmnd (..., K), unvoiced (..., K)."""
        W, tau_max = self.integration, self.tau_max
        x = frames.float()
        # Difference function d(tau) = sum_j (x_j - x_{j+tau})^2, j < W,
        # = e0 + e_tau - 2 r(tau), with the cross term computed by FFT.
        spec = torch.fft.rfft(x, self.n_fft)
        head = torch.fft.rfft(x[..., :W], self.n_fft)
        r = torch.fft.irfft(spec * head.conj(), self.n_fft)[..., : tau_max + 1]
        sq = F.pad(x.square().cumsum(-1), (1, 0))
        taus = torch.arange(tau_max + 1, device=x.device)
        e_tau = sq[..., taus + W] - sq[..., taus]
        d = (sq[..., W : W + 1] + e_tau - 2 * r).clamp_min(0)

        # Cumulative mean normalized difference d'(tau), d'(0) = 1.
        cum = d[..., 1:].cumsum(-1)
        cmnd = torch.cat(
            [torch.ones_like(d[..., :1]), d[..., 1:] * taus[1:] / cum.clamp_min(1e-8)],
            dim=-1,
        )
        cmnd[..., : self.tau_min] = 2.0  # outside the search range

        # First tau below the threshold that is also a local minimum (Yin
        # step 4); without one, the global minimum and "unvoiced".
        nxt = torch.cat([cmnd[..., 1:], cmnd[..., -1:]], dim=-1)
        local_min = cmnd <= nxt
        below = cmnd[..., None, :] < self.thresholds[:, None]  # (..., K, tau)
        hit = below & local_min[..., None, :]
        found = hit.any(-1)
        first = hit.float().argmax(-1)
        best = cmnd.argmin(-1, keepdim=True).expand_as(first)
        tau = torch.where(found, first, best)  # (..., K)

        # Parabolic interpolation around tau for sub-sample precision.
        c = cmnd[..., None, :].expand(*tau.shape, cmnd.shape[-1])
        left = c.gather(-1, (tau - 1).clamp_min(0)[..., None])[..., 0]
        mid = c.gather(-1, tau[..., None])[..., 0]
        right = c.gather(-1, (tau + 1).clamp_max(tau_max)[..., None])[..., 0]
        denom = left - 2 * mid + right
        shift = torch.where(denom.abs() > 1e-8, 0.5 * (left - right) / denom, 0.0)
        period = tau.float() + shift.clamp(-1, 1)
        f0 = self.sample_rate / period.clamp_min(1.0)

        silent = x.var(-1, unbiased=False) < self.silence_var
        unvoiced = (~found) | silent[..., None]

        return f0, mid.clamp(0, 2), unvoiced.float()

    # ----------------------------------------------------------- whitening
    def whiten(
        self, log_f0: torch.Tensor, voiced: torch.Tensor, mode: str, stats=None
    ) -> tuple[torch.Tensor, tuple | None]:
        """log_f0, voiced: (B, T, K). Returns whitened f0 and the final sums."""
        v = voiced
        s0, s1, s2 = v, v * log_f0, v * log_f0.square()

        if mode == "utterance":
            n, m1, m2 = (s.sum(1, keepdim=True) for s in (s0, s1, s2))
            final = None
        elif mode == "running":
            n, m1, m2 = (s.cumsum(1) for s in (s0, s1, s2))
            if stats is not None:  # sums carried over from earlier chunks
                n, m1, m2 = n + stats[0], m1 + stats[1], m2 + stats[2]
            final = (n[:, -1:], m1[:, -1:], m2[:, -1:])
        else:
            raise ValueError(f"unknown whitening mode {mode!r}")

        mean = m1 / n.clamp_min(1)
        var = (m2 - n * mean.square() + self.prior_frames * self.prior_var) / (
            n + self.prior_frames
        )
        white = (log_f0 - mean) / var.clamp_min(1e-4).sqrt()

        return torch.where(v > 0, white, torch.zeros_like(white)), final

    # -------------------------------------------------------------- forward
    def forward(self, wav: torch.Tensor, whitening: str = "utterance") -> torch.Tensor:
        """wav (B, L) with L a multiple of hop -> (B, 10, L / hop)."""
        if wav.shape[-1] % self.hop:
            raise ValueError("length must be a multiple of the hop size")

        x = wav.float()
        context = self.window - self.hop

        if self.is_streaming:
            whitening = "running"
            past, stats = self.state if self.state is not None else (None, None)
            past = past if past is not None else x.new_zeros(x.shape[0], context)
            x = torch.cat([past, x], dim=-1)
        else:
            stats = None
            x = F.pad(x, (context, 0))

        frames = x.unfold(-1, self.window, self.hop)  # (B, T, window)

        f0, cmnd, unvoiced = self.yin(frames)
        voiced = 1.0 - unvoiced
        log_f0 = torch.log(f0) * voiced
        white, final = self.whiten(log_f0, voiced, whitening, stats)

        # Energy of the centre frame of the window, as log variance / 10.
        start = (self.window - self.hop) // 2
        energy = frames[..., start : start + self.hop].var(-1, unbiased=False)
        energy = torch.log(energy + 1e-6)[..., None] / 10

        if self.is_streaming:
            self.state = (x[..., x.shape[-1] - context :], final)

        feats = torch.cat([white, cmnd, unvoiced, energy], dim=-1)  # (B, T, 10)
        return feats.transpose(1, 2).to(wav.dtype)
