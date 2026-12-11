"""Convert a recording to another voice with a trained StreamVC checkpoint.

The source provides what is said and how (content, intonation); the
reference provides the voice (a few seconds of the target speaker). For a
browser UI run `python web_ui/server.py`; for live microphone conversion run
`python realtime.py`.

Usage:
    python convert.py --ckpt lightning_logs/version_0/checkpoints/last.ckpt \
        --source speech.wav --reference target_speaker.wav --output outputs/converted.wav
    # streaming simulation with 20 ms chunks on the CPU (reports latency / RTF):
    python convert.py ... --mode streaming --chunk_frames 1 --device cpu
    # export only the converter weights (small file without discriminators):
    python convert.py --ckpt last.ckpt --export streamvc_generator.pt
    # weights for the Rust app (stream_vc/):
    python convert.py --ckpt last.ckpt --export_safetensors streamvc.safetensors
"""

from __future__ import annotations

import argparse
import json

import torch

from utils.audio import load_audio_segment, save_audio, to_mono
from utils.inference import StreamVCEngine, export_generator, export_safetensors


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--ckpt",
        required=True,
        help="Lightning checkpoint (.ckpt) or exported generator (.pt)",
    )
    p.add_argument("--source", help="Speech to convert")
    p.add_argument("--reference", help="Target speaker audio (about 3-10 s)")
    p.add_argument("--output", default="outputs/converted.wav")
    p.add_argument("--mode", choices=("streaming", "offline"), default="streaming")
    p.add_argument(
        "--chunk_frames", type=int, default=1, help="Streaming chunk in 20 ms frames"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--threads", type=int, default=0, help="CPU threads (0 = torch default)"
    )
    p.add_argument("--export", help="Write the generator weights to this file and exit")
    p.add_argument(
        "--export_safetensors",
        help="Write folded fp32 weights + config for the Rust app and exit",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.export_safetensors:
        config = export_safetensors(args.ckpt, args.export_safetensors)
        print(f"Saved {args.export_safetensors} ({config['architecture']})")
        return
    if args.export:
        export_generator(args.ckpt, args.export)
        print(f"Saved {args.export}")
        return
    if not args.source or not args.reference:
        raise SystemExit("--source and --reference are required")
    if args.threads:
        torch.set_num_threads(args.threads)
    engine = StreamVCEngine(args.ckpt, device=args.device)

    def load(path: str) -> torch.Tensor:
        wav, sr = load_audio_segment(path)
        return engine.prepare(to_mono(wav), sr)

    result = engine.convert(
        load(args.source), load(args.reference), args.mode, args.chunk_frames
    )
    save_audio(args.output, result.converted, engine.sample_rate)
    print(f"Saved {args.output}")
    print(json.dumps(result.stats, indent=2))


if __name__ == "__main__":
    main()
