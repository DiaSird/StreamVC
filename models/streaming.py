"""Causal convolutions that also run chunk by chunk (streaming inference).

Every layer of the StreamVC generator is causal (paper Section 2.4.1). The two
convolution modules below compute exactly the same result whether a signal is
processed in one call (training, offline conversion) or split into chunks
(real-time inference), as long as every chunk is a whole number of 20 ms
frames (320 samples at 16 kHz):

* `CausalConv1d` pads `(k - 1) * dilation + 1 - stride` zeros on the left.
  In streaming mode it keeps the last samples of the previous chunk instead.
* `CausalConvTranspose1d` (upsampling, kernel = 2 * stride) drops the last
  `kernel - stride` output samples, which would need future input. In
  streaming mode those samples are kept and added to the next chunk's output
  (overlap-add), so nothing is lost.

`streaming(model)` switches every such layer of a model to streaming mode and
resets its buffers:

    with streaming(model):
        for chunk in chunks:          # (B, C, n * 320)
            out = model(chunk)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class StreamingModule(nn.Module):
    """Base class of layers that keep a state between chunks."""

    def __init__(self) -> None:
        super().__init__()
        self.is_streaming = False
        # Layer-specific carry-over between chunks (tensors or tuples of them).
        self.state: Any = None

    def reset_state(self) -> None:
        self.state = None


@contextmanager
def streaming(model: nn.Module):
    """Run `model` chunk by chunk inside this block (states are reset on entry and exit)."""
    layers = [m for m in model.modules() if isinstance(m, StreamingModule)]
    for m in layers:
        m.is_streaming, m.state = True, None
    try:
        yield model
    finally:
        for m in layers:
            m.is_streaming, m.state = False, None


class CausalConv1d(StreamingModule):
    """Conv1d whose output frame t only depends on inputs up to the end of frame t."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride, 0, dilation, groups, bias
        )
        self.stride = stride
        self.pad = (kernel_size - 1) * dilation + 1 - stride
        if self.pad < 0:
            raise ValueError("kernel_size must cover the stride")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_streaming:
            return self.conv(F.pad(x, (self.pad, 0)))
        if x.shape[-1] % self.stride:
            raise ValueError(
                f"chunk of {x.shape[-1]} samples is not a multiple of {self.stride}"
            )

        n = x.shape[-1]
        past = (
            self.state
            if self.state is not None
            else x.new_zeros(*x.shape[:-1], self.pad)
        )
        x = torch.cat([past, x], dim=-1)
        self.state = x[..., n:]  # the last `pad` samples

        return self.conv(x)


class CausalConvTranspose1d(StreamingModule):
    """ConvTranspose1d (upsampling by `stride`) with the future-dependent tail trimmed."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int
    ) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride)
        self.stride = stride
        self.trim = kernel_size - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The bias is added after the overlap-add so it is counted once.
        y = F.conv_transpose1d(x, self.conv.weight, None, self.stride)
        assert self.conv.bias is not None
        bias = self.conv.bias[:, None]

        if self.trim == 0:
            return y + bias
        if self.is_streaming:
            if self.state is not None:
                y = torch.cat(
                    [y[..., : self.trim] + self.state, y[..., self.trim :]], -1
                )
            self.state = y[..., -self.trim :]

        return y[..., : -self.trim] + bias
