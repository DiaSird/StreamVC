"""Convert StreamVC checkpoints (.ckpt / .pt) to .safetensors for the Rust app.

Accepts the files the Python project writes:

* Lightning checkpoints (`lightning_logs/.../checkpoints/*.ckpt`),
* generator exports (`python convert.py --ckpt X.ckpt --export gen.pt`).

The output holds the generator only, in float32, with weight normalization
folded into plain weights and the model configuration as JSON metadata
("streamvc_config"), which is what `stream_vc_core::model::Model::load`
expects. The pseudo-label head and the discriminators are dropped.

Usage (from the repository root or anywhere):

    python stream_vc/tools/pt_to_safetensors.py last.ckpt
    python stream_vc/tools/pt_to_safetensors.py gen.pt -o models/voice.safetensors
    python stream_vc/tools/pt_to_safetensors.py runs/*/checkpoints/last.ckpt --out-dir exported/

By default every file is verified after writing: the .safetensors weights are
loaded into a fresh PyTorch model and its output is compared with the
original checkpoint on a test signal (streaming and offline).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.streaming import streaming  # noqa: E402
from models.streamvc import HOP, StreamVC  # noqa: E402
from utils.inference import load_generator, save_safetensors  # noqa: E402


def output_path(src: Path, out: str | None, out_dir: str | None) -> Path:
    if out:
        return Path(out)
    name = src.stem + ".safetensors"
    # Lightning's last.ckpt / step*.ckpt: name the file after the run folder.
    if src.suffix == ".ckpt" and src.parent.name == "checkpoints":
        name = f"{src.parent.parent.name}_{src.stem}.safetensors"
    return (Path(out_dir) if out_dir else src.parent) / name


def test_signal(seconds: float = 1.0, sr: int = 16000) -> torch.Tensor:
    """Gliding harmonic tone: voiced frames for the f0 path, a pause for unvoiced."""
    n = int(seconds * sr)
    t = torch.arange(n) / sr
    f0 = 140 + 50 * torch.sin(2 * math.pi * 0.8 * t)
    phase = 2 * math.pi * torch.cumsum(f0, 0) / sr
    k = torch.arange(1, 5, dtype=phase.dtype)[:, None]
    wav = (torch.sin(k * phase) / k).sum(0) * 0.2
    wav[n // 3 : n // 2] = 0.0
    return wav


@torch.no_grad()
def verify(original: StreamVC, path: Path) -> float:
    """Max |difference| between the original model and the exported weights."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), "pt") as f:
        config = json.loads((f.metadata() or {})["streamvc_config"])
    params = inspect.signature(StreamVC.__init__).parameters
    kwargs = {k: v for k, v in config.items() if k in params}
    kwargs["weight_norm"] = False  # the export holds folded weights
    model = StreamVC(**kwargs).eval()
    missing, unexpected = model.load_state_dict(load_file(str(path)), strict=False)
    missing = [k for k in missing if not k.startswith("content_head")]
    if missing or unexpected:
        raise RuntimeError(
            f"weights do not match the config: missing {missing[:5]}, unexpected {unexpected[:5]}"
        )

    wav = test_signal()[None]
    ref = test_signal(0.8)[None] * 0.7
    m_a, m_b = original, model
    worst = 0.0
    spk_a, spk_b = m_a.speaker_embedding(ref), m_b.speaker_embedding(ref)
    worst = max(worst, float((spk_a - spk_b).abs().max()))
    out_a, _ = m_a(wav, spk_a, whitening="utterance")
    out_b, _ = m_b(wav, spk_b, whitening="utterance")
    worst = max(worst, float((out_a - out_b).abs().max()))
    pieces = []
    for m, spk in ((m_a, spk_a), (m_b, spk_b)):
        with streaming(m):
            pieces.append(
                torch.cat(
                    [
                        m(wav[:, i : i + HOP], spk)[0]
                        for i in range(0, wav.shape[1], HOP)
                    ],
                    -1,
                )
            )
    worst = max(worst, float((pieces[0] - pieces[1]).abs().max()))
    return worst


def check_format(src: Path) -> None:
    """Fail early with a readable message for files that are not StreamVC checkpoints."""
    import torch

    data = torch.load(src, map_location="cpu", weights_only=False)
    state = data.get("state_dict") if isinstance(data, dict) else None
    if not isinstance(state, dict) or not any(k.startswith("model.") for k in state):
        raise ValueError(
            "not a StreamVC checkpoint (expected a Lightning .ckpt or a .pt from "
            "`convert.py --export`; bare state_dicts, k-means files and "
            "SoundStorm-era checkpoints cannot be converted)"
        )
    if not data.get("hyper_parameters"):
        print(
            f"{src}: no hyper_parameters, assuming default StreamVC-v1 sizes",
            file=sys.stderr,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("inputs", nargs="+", help=".ckpt or .pt files")
    p.add_argument("-o", "--output", help="Output file (only with a single input)")
    p.add_argument(
        "--out-dir", help="Folder for the outputs (default: next to each input)"
    )
    p.add_argument(
        "--no-verify", action="store_true", help="Skip the output comparison"
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    args = p.parse_args()
    if args.output and len(args.inputs) > 1:
        p.error("--output needs a single input; use --out-dir for several")

    failed = 0
    for name in args.inputs:
        src = Path(name)
        dst = output_path(src, args.output, args.out_dir)
        try:
            if dst.exists() and not args.force:
                raise FileExistsError(f"{dst} exists (use --force to overwrite)")
            check_format(src)
            model, hp = load_generator(str(src), "cpu")
            dst.parent.mkdir(parents=True, exist_ok=True)
            config = save_safetensors(model, hp, str(dst))
            size = dst.stat().st_size / 2**20
            msg = (
                f"{src} -> {dst} (StreamVC-{config['architecture']}, "
                f"{sum(t.numel() for t in model.parameters()) / 1e6:.1f}M params, {size:.1f} MB)"
            )
            if not args.no_verify:
                diff = verify(model, dst)
                if diff > 1e-4:
                    raise RuntimeError(
                        f"verification failed: outputs differ by {diff:.2e}"
                    )
                msg += f", verified (max diff {diff:.1e})"
            print(msg, flush=True)
        except (
            Exception
        ) as exc:  # noqa: BLE001 - report and continue with the next file
            failed += 1
            print(
                f"{src}: ERROR {type(exc).__name__}: {exc}", file=sys.stderr, flush=True
            )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
