"""Rough GPU memory estimate for a training config (shown as a bar in the UI).

A StreamVC training step holds:

* static: generator + discriminator weights, their gradients and the two Adam
  moment buffers (4 copies of every parameter, fp32),
* the frozen pseudo-label teacher (HuBERT layers 1..teacher_layer),
* activations of the generator and the discriminators, linear in the audio
  per batch (batch_size x segment_seconds) because everything is
  convolutional.

Constants measured on an RTX 3060 Laptop 6 GB (torch 2.15, paper-size model,
HuBERT-Base) with torch.cuda.max_memory_allocated: batch 2-8 x 0.64-1.28 s.
The teacher size is scaled by its parameter count when another one is set.
"""

from __future__ import annotations

import inspect

import torch
import yaml

from api_error import ApiError

GB = 2**30
ACT_GB_PER_SECOND = {"16": 0.34, "32": 0.59, "64": 1.18}  # audio seconds per batch
ACT_OFFSET_GB = {"16": 0.02, "32": 0.14, "64": 0.28}
# StreamVC-v2 (ConvNeXt + iSTFT generator, MPD + MRD discriminators): fitted
# to the peak *reserved* memory of real training runs (bf16, batch 8 / 10 x
# 1.28 s: 4.90 / 5.86 GB); its allocator overhead is larger than v1's, hence
# the negative offset. fp32 scaled by the allocated-memory ratio (x1.57).
ACT_GB_PER_SECOND_V2 = {"16": 0.34, "32": 0.53, "64": 1.06}
ACT_OFFSET_GB_V2 = {"16": -0.39, "32": -0.39, "64": -0.39}
HUBERT_BASE_L7_GB = 0.22  # fp32 weights of layers 1..7 + front-end
HUBERT_BASE_L7_PARAMS = 55e6
CUDA_CONTEXT_GB = 0.3  # driver context, not seen by the PyTorch allocator
ALLOCATOR_OVERHEAD = 1.1  # reserved vs allocated


def _defaults(cls) -> dict:
    return {
        name: p.default
        for name, p in inspect.signature(cls.__init__).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


def count_parameters(model_args: dict) -> tuple[int, int]:
    """Exact (generator, discriminator) parameter counts on the meta device."""
    from models.discriminators import Discriminators
    from models.streamvc import StreamVC

    keys = inspect.signature(StreamVC.__init__).parameters
    kwargs = {k: v for k, v in model_args.items() if k in keys}
    if "num_units" in model_args:
        kwargs["num_units"] = model_args["num_units"]
    with torch.device("meta"):
        gen = StreamVC(**kwargs)
        disc = Discriminators(
            int(model_args.get("wave_scales", 3)),
            stft_ffts=tuple(model_args.get("stft_ffts") or ()),
            mpd_periods=tuple(model_args.get("mpd_periods") or ()),
            mrd_ffts=tuple(model_args.get("mrd_ffts") or ()),
        )
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    return count(gen), count(disc)


def gpu_info() -> list[dict]:
    if not torch.cuda.is_available():
        return []
    gpus = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        gpus.append(
            {"index": index, "name": props.name, "total_gb": props.total_memory / GB}
        )
    return gpus


def _precision_kind(precision) -> str:
    text = str(precision if precision is not None else "32-true")
    if text.startswith("64"):
        return "64"
    if text.startswith("32") or text == "transformer-engine-float16":
        return "32"
    return "16"  # 16-mixed, bf16-mixed, ...


def _teacher_gb(name: str, layer: int) -> float:
    """HuBERT-Base layer 7 measured; others scaled by their config size."""
    if name == "facebook/hubert-base-ls960" and layer == 7:
        return HUBERT_BASE_L7_GB
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(name)
        per_layer = 12 * cfg.hidden_size**2  # attention + 4x FFN
        params = layer * per_layer + 4.2e6  # + conv front-end
        return HUBERT_BASE_L7_GB * params / HUBERT_BASE_L7_PARAMS
    except Exception:  # noqa: BLE001 - offline: assume the measured teacher
        return HUBERT_BASE_L7_GB


def estimate(text: str) -> dict:
    """Parse a config YAML and estimate the peak GPU memory of one GPU in GB."""
    from dataloaders.datamodule import StreamVCDataModule
    from models.lightning_module import StreamVCModule

    try:
        config = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ApiError("yaml_error", str(exc)) from exc
    if not isinstance(config, dict):
        raise ApiError("yaml_error", "top level must be a mapping")

    def section(name: str) -> dict:
        value = config.get(name)
        return value if isinstance(value, dict) else {}

    trainer = section("trainer")
    model = {**_defaults(StreamVCModule), **section("model")}
    data = {**_defaults(StreamVCDataModule), **section("data")}

    gpus = gpu_info()
    accelerator = str(trainer.get("accelerator", "auto")).lower()
    uses_gpu = bool(gpus) and accelerator in ("auto", "gpu", "cuda")
    devices = trainer.get("devices", "auto")
    if isinstance(devices, list):
        gpu_indices = [d for d in devices if isinstance(d, int)]
    elif isinstance(devices, int) and devices > 0:
        gpu_indices = list(range(devices))
    else:
        gpu_indices = list(range(len(gpus)))
    gpu_indices = [i for i in gpu_indices if 0 <= i < len(gpus)] or [0]

    try:
        gen, disc = count_parameters(model)
        seconds = int(data["batch_size"]) * float(data["segment_seconds"])
        teacher = _teacher_gb(str(model["teacher_name"]), int(model["teacher_layer"]))
    except (TypeError, ValueError, KeyError) as exc:
        raise ApiError("estimate_failed", str(exc)) from exc

    kind = _precision_kind(trainer.get("precision"))
    param_bytes = 8 if kind == "64" else 4
    static = 4 * (gen + disc) * param_bytes / GB  # weights, grads, Adam m and v
    v2 = model.get("architecture") == "v2"
    per_second = (ACT_GB_PER_SECOND_V2 if v2 else ACT_GB_PER_SECOND)[kind]
    step = per_second * seconds + (ACT_OFFSET_GB_V2 if v2 else ACT_OFFSET_GB)[kind]
    total = (static + teacher + step) * ALLOCATOR_OVERHEAD + CUDA_CONTEXT_GB
    return {
        "uses_gpu": uses_gpu,
        "gpus": [gpus[i] for i in gpu_indices] if uses_gpu else [],
        "estimate_gb": round(total, 2),
        "params": gen + disc,
        "breakdown": {
            "static_gb": round(static, 2),
            "codec_gb": round(teacher, 2),  # key kept for the UI: teacher model
            "model_step_gb": round(step, 2),
        },
    }
