"""Live voice conversion: microphone -> StreamVC -> speakers.

Audio is processed in blocks of `--chunk_frames` x 20 ms (see utils/live.py).
The output lags the microphone by the model latency (60 ms) plus one block,
the compute time and the sound card buffers; the running statistics are
printed every second. Use headphones: the speakers must not feed back into
the microphone. The web UI offers the same in its "Live" card.

Usage:
    python realtime.py --list-devices
    python realtime.py --ckpt last.ckpt --reference target_speaker.wav
    python realtime.py --ckpt last.ckpt --reference target.wav --input 1 --output 4 --device cuda --chunk_frames 1
"""

from __future__ import annotations

import argparse
import time

import torch

from utils.audio import load_audio_segment, to_mono
from utils.inference import StreamVCEngine
from utils.live import LiveSession, list_devices


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt")
    p.add_argument("--reference", help="Target speaker audio")
    p.add_argument(
        "--chunk_frames",
        type=int,
        default=2,
        help="Block size in 20 ms frames (CPU: 2+, CUDA: 1)",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--input", type=int, default=None, help="Input device index")
    p.add_argument("--output", type=int, default=None, help="Output device index")
    p.add_argument(
        "--passthrough", action="store_true", help="Monitor the microphone unconverted"
    )
    p.add_argument("--list-devices", action="store_true")
    args = p.parse_args()

    if args.list_devices:
        devices = list_devices()
        for kind in ("inputs", "outputs"):
            print(kind)
            for d in devices[kind]:
                print(f"  {d['index']:3d}  {d['name']}  [{d['api']}, {d['rate']} Hz]")
        return
    if not args.ckpt or not args.reference:
        raise SystemExit("--ckpt and --reference are required")

    engine = StreamVCEngine(args.ckpt, device=args.device)
    wav, sr = load_audio_segment(args.reference)
    session = LiveSession(
        engine,
        engine.prepare(to_mono(wav), sr),
        args.input,
        args.output,
        args.chunk_frames,
        args.passthrough,
    )
    print(
        f"Live: {session.devices[0]} -> {session.devices[1]} at {session.rate} Hz, "
        f"blocks of {1000 * session.block / session.rate:.0f} ms. Ctrl+C to stop.",
        flush=True,
    )
    try:
        while session.running:
            time.sleep(1)
            s = session.status()
            print(
                f"\rcompute {s['compute_mean_ms']:5.1f}/{s['compute_p95_ms']:5.1f} ms  "
                f"rtf {s['rtf']:.2f}  latency {s['latency_ms']:5.0f} ms  "
                f"underruns {s['underruns']}  in {s['in_level']:.2f} out {s['out_level']:.2f}   ",
                end="",
                flush=True,
            )
        if session.error:
            print(f"\nerror: {session.error}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        session.stop()


if __name__ == "__main__":
    main()
