"""Voice conversion engine shared by convert.py, realtime.py and the web UI.

Two modes:
* offline: the whole source in one pass; f0 whitening uses utterance
  statistics (paper: training and evaluation).
* streaming: the source is fed in chunks of `chunk_frames` x 20 ms exactly as
  a live stream would be, with running f0 statistics (paper Section 2.4).
  The time spent on every chunk is measured, which gives the real-time factor
  and the end-to-end latency:
      architectural latency (frame + lookahead, 60 ms)
      + buffering (chunk - 1 frame) + compute time of one chunk.

Only the generator is used; HuBERT and the discriminators are not needed.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize

from models.streaming import streaming
from models.streamvc import StreamVC
from utils.resample import resample


def load_generator(ckpt_path: str, device: str = "cpu") -> tuple[StreamVC, dict]:
    """StreamVC generator from a Lightning checkpoint (or an exported .pt)."""
    data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = dict(data.get("hyper_parameters", {}))
    keys = inspect.signature(StreamVC.__init__).parameters  # includes architecture
    model = StreamVC(**{k: v for k, v in hp.items() if k in keys and k != "self"})
    prefix = "model."
    state = {
        k[len(prefix) :]: v
        for k, v in data["state_dict"].items()
        if k.startswith(prefix)
    }
    model.load_state_dict(state)
    # Weight normalization recomputes every weight on every call; fold it into
    # plain weights for inference (identical outputs, much less overhead per chunk).
    for module in model.modules():
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(
                module, "weight", leave_parametrized=True
            )
    return model.to(device).eval(), hp


def export_generator(ckpt_path: str, out_path: str) -> None:
    """Small file with only the converter weights (no discriminators / optimizer)."""
    data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    torch.save(
        {
            "hyper_parameters": data.get("hyper_parameters", {}),
            "state_dict": {
                k: v for k, v in data["state_dict"].items() if k.startswith("model.")
            },
        },
        out_path,
    )


def export_safetensors(ckpt_path: str, out_path: str) -> dict:
    """Inference weights for the Rust app (stream_vc/): folded, fp32, + config.

    Weight normalization is folded into plain weights; the pseudo-label head is
    left out. The model configuration is stored as JSON in the metadata
    ("streamvc_config").
    """
    model, hp = load_generator(ckpt_path, "cpu")
    return save_safetensors(model, hp, out_path)


def save_safetensors(
    model: StreamVC, hp: dict, out_path: str, extra: dict | None = None
) -> dict:
    """Write a (weight-norm folded) generator for the Rust app; see export_safetensors."""
    import json

    from safetensors.torch import save_file

    import copy

    model = copy.deepcopy(model)
    for module in model.modules():  # fold weight normalization
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(
                module, "weight", leave_parametrized=True
            )
    params = inspect.signature(StreamVC.__init__).parameters
    config = {
        k: p.default
        for k, p in params.items()
        if p.default is not inspect.Parameter.empty
    }
    config.update({k: v for k, v in hp.items() if k in params and k != "self"})
    config.update(
        architecture=model.architecture,
        hop=model.hop,
        lookahead=model.lookahead,
        sample_rate=model.sample_rate,
        use_f0=model.use_f0,
        latency_ms=model.latency_ms,
        format_version=1,
    )
    state = {
        k: v.detach().float().contiguous()
        for k, v in model.state_dict().items()
        if not k.startswith("content_head")
    }
    state.update(extra or {})
    save_file(state, out_path, metadata={"streamvc_config": json.dumps(config)})
    return config


@dataclass
class ConversionResult:
    converted: torch.Tensor  # (S,) at the model rate, aligned to the source
    stats: dict = field(default_factory=dict)


class StreamVCEngine:
    """Loads a checkpoint once and converts on demand."""

    def __init__(self, ckpt_path: str, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_path = ckpt_path
        self.model, self.hparams = load_generator(ckpt_path, self.device)
        self.sample_rate = self.model.sample_rate
        self.hop = self.model.hop

    def describe(self) -> dict:
        num_params = sum(p.numel() for p in self.model.parameters())
        streamed = sum(
            p.numel()
            for m in (self.model.content_encoder, self.model.decoder)
            for p in m.parameters()
        )
        return {
            "ckpt": self.ckpt_path,
            "device": self.device,
            "params_m": round(num_params / 1e6, 1),
            "stream_params_m": round(streamed / 1e6, 1),
            "sample_rate": self.sample_rate,
            "latency_ms": self.model.latency_ms,
            "teacher": self.hparams.get("teacher_name"),
        }

    def prepare(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Any mono waveform (S,) -> model rate on the engine device."""
        return resample(waveform.float(), sample_rate, self.sample_rate).to(self.device)

    def _sync(self) -> None:
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()

    @torch.no_grad()
    def speaker(self, reference: torch.Tensor) -> torch.Tensor:
        """Reference waveform (S,) at the model rate -> speaker embedding (1, D)."""
        length = max(self.hop, reference.shape[-1] // self.hop * self.hop)
        ref = F.pad(reference, (0, max(0, length - reference.shape[-1])))[:length]
        return self.model.speaker_embedding(ref[None])

    @torch.no_grad()
    def convert(
        self,
        source: torch.Tensor,
        reference: torch.Tensor,
        mode: str = "streaming",
        chunk_frames: int = 1,
    ) -> ConversionResult:
        """source / reference: (S,) at the model rate on the engine device."""
        start = time.perf_counter()
        spk = self.speaker(reference)
        self._sync()
        spk_time = time.perf_counter() - start
        duration = source.shape[-1] / self.sample_rate

        if mode == "offline":
            t0 = time.perf_counter()
            out = self.model.convert(source[None], spk, whitening="utterance")[0]
            self._sync()
            elapsed = time.perf_counter() - t0
            stats = {"mode": "offline", "rtf": round(elapsed / max(duration, 1e-6), 4)}
        elif mode == "streaming":
            out, chunk_ms = self.stream(source, spk, chunk_frames)
            elapsed = sum(chunk_ms) / 1000
            chunk_s = chunk_frames * self.hop / self.sample_rate
            ms = torch.tensor(chunk_ms)
            p95 = float(ms.quantile(0.95)) if len(ms) else 0.0
            buffering = 1000 * chunk_s - 1000 * self.hop / self.sample_rate
            stats = {
                "mode": "streaming",
                "chunk_ms": round(1000 * chunk_s, 1),
                "chunks": len(chunk_ms),
                "chunk_compute_mean_ms": round(float(ms.mean()) if len(ms) else 0.0, 2),
                "chunk_compute_p95_ms": round(p95, 2),
                "rtf": round(
                    float(ms.mean()) / (1000 * chunk_s) if len(ms) else 0.0, 4
                ),
                # Paper metric: architectural latency + inference time of one chunk.
                "latency_ms": round(self.model.latency_ms + buffering + p95, 1),
                "realtime": bool(p95 < 1000 * chunk_s),
            }
        else:
            raise ValueError(f"unknown mode {mode!r}")

        stats.update(
            duration_s=round(duration, 2),
            elapsed_s=round(elapsed + spk_time, 3),
            speaker_ms=round(1000 * spk_time, 1),
            architectural_latency_ms=self.model.latency_ms,
            device=str(self.device),
        )
        return ConversionResult(out.cpu(), stats)

    @torch.no_grad()
    def stream(
        self, source: torch.Tensor, spk: torch.Tensor, chunk_frames: int = 1
    ) -> tuple[torch.Tensor, list[float]]:
        """Chunked conversion; returns the aligned output and per-chunk times (ms)."""
        length = source.shape[-1]
        delay = self.model.lookahead * self.hop
        chunk = chunk_frames * self.hop
        total = -(-(length + delay) // chunk) * chunk
        x = F.pad(source, (0, total - length))[None]
        pieces, times = [], []
        with streaming(self.model):
            for i in range(0, total, chunk):
                t0 = time.perf_counter()
                piece, _ = self.model(x[:, i : i + chunk], spk)
                self._sync()
                times.append(1000 * (time.perf_counter() - t0))
                pieces.append(piece)
        out = torch.cat(pieces, dim=-1)[0, delay : delay + length]
        return out, times


class RealtimeConverter:
    """Stateful converter for a live stream: push 20 ms multiples, get audio back.

    The output lags the input by `latency_ms` (frame + lookahead).
    """

    def __init__(self, engine: StreamVCEngine, reference: torch.Tensor) -> None:
        self.engine = engine
        self.spk = engine.speaker(reference)
        self.pending = torch.zeros(0, device=engine.device)
        self._ctx = streaming(engine.model)
        self._ctx.__enter__()

    @torch.no_grad()
    def push(self, samples: torch.Tensor) -> torch.Tensor:
        """Model-rate samples (any count) -> converted samples (multiple of 320)."""
        hop = self.engine.hop
        self.pending = torch.cat([self.pending, samples.to(self.engine.device).float()])
        usable = self.pending.shape[0] // hop * hop
        if usable == 0:
            return torch.zeros(0)
        x, self.pending = self.pending[:usable], self.pending[usable:]
        out, _ = self.engine.model(x[None], self.spk)
        return out[0].cpu()

    def close(self) -> None:
        self._ctx.__exit__(None, None, None)
