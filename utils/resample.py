"""Band-limited (windowed-sinc) resampling implemented with plain torch.

Idea (polyphase resampling):
    To convert from `orig_sr` to `new_sr`, reduce the ratio to integers
    orig = orig_sr / g and new = new_sr / g (g = gcd). Every block of `orig`
    input samples produces exactly `new` output samples. Output sample j of a
    block sits at the fractional input position j * orig / new. Its value is a
    weighted sum of nearby input samples, where the weights are a low-pass
    sinc filter (to avoid aliasing) multiplied by a Hann window (to make the
    filter finite). Each of the `new` output phases has its own filter, so we
    stack them as `new` output channels of a single strided conv1d.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=16)
def _sinc_kernel(
    orig: int, new: int, lowpass_width: int, rolloff: float
) -> tuple[torch.Tensor, int]:
    """Build the polyphase filter bank.

    Returns:
        kernel: (new, 1, kernel_size) filters, one per output phase.
        width: Number of input samples of context on each side.
    """
    # Cutoff relative to the lower of the two Nyquist frequencies.
    base_freq = min(orig, new) * rolloff
    # How many input samples each side of the centre the filter covers.
    width = math.ceil(lowpass_width * orig / base_freq)

    # Input sample offsets covered by the filter: [-width, ..., width + orig).
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, :] / orig
    # Fractional position of each output phase, in units of input blocks.
    phase = -torch.arange(new, dtype=torch.float64)[:, None] / new
    t = (phase + idx) * base_freq  # time measured in cutoff periods
    t = t.clamp(-lowpass_width, lowpass_width)

    window = torch.cos(t * math.pi / lowpass_width / 2) ** 2  # Hann window
    t = t * math.pi
    sinc = torch.where(t == 0, torch.ones_like(t), torch.sin(t) / t)
    kernel = sinc * window * (base_freq / orig)  # normalise DC gain to 1
    return kernel.to(torch.float32)[:, None, :], width


def resample(
    waveform: torch.Tensor,
    orig_sr: int,
    new_sr: int,
    lowpass_width: int = 6,
    rolloff: float = 0.99,
) -> torch.Tensor:
    """Resample the last dimension of `waveform` from `orig_sr` to `new_sr`.

    Args:
        waveform: Tensor of shape (..., samples).
        lowpass_width: Number of sinc zero-crossings on each side (quality).
        rolloff: Cutoff as a fraction of the lower Nyquist frequency.

    Returns:
        Tensor of shape (..., ceil(samples * new_sr / orig_sr)).
    """
    if orig_sr == new_sr:
        return waveform
    g = math.gcd(orig_sr, new_sr)
    orig, new = orig_sr // g, new_sr // g

    kernel, width = _sinc_kernel(orig, new, lowpass_width, rolloff)
    kernel = kernel.to(device=waveform.device, dtype=waveform.dtype)

    shape = waveform.shape
    x = waveform.reshape(-1, 1, shape[-1])  # (batch, 1, samples)
    num_samples = shape[-1]
    # Pad so that every output position has full filter context.
    x = F.pad(x, (width, width + orig))
    # One conv output channel per phase; stride `orig` jumps one block.
    y = F.conv1d(x, kernel, stride=orig)  # (batch, new, blocks)
    # Interleave the phases: (batch, blocks, new) -> (batch, blocks * new).
    y = y.transpose(1, 2).reshape(x.shape[0], -1)
    target_length = math.ceil(new * num_samples / orig)
    return y[..., :target_length].reshape(*shape[:-1], target_length)
