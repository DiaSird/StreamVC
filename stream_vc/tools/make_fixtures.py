"""Reference outputs of the Python StreamVC for the Rust parity tests.

Builds small random-weight v1 and v2 generators, runs them offline and in
streaming mode on a speech-like test signal, and writes one .safetensors per
architecture to core/tests/fixtures/: the weights + config (as exported by
`convert.py --export_safetensors`) plus the tensors "test.*".

    python stream_vc/tools/make_fixtures.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.streaming import streaming  # noqa: E402
from models.streamvc import HOP, StreamVC  # noqa: E402
from utils.inference import save_safetensors  # noqa: E402
from utils.resample import resample  # noqa: E402

SMALL = {
    "v1": dict(content_channels=8, speaker_channels=4, decoder_channels=4),
    "v2": dict(
        architecture="v2",
        content_channels=32,
        speaker_channels=16,
        speaker_dim=16,
        decoder_channels=16,
        encoder_blocks=2,
        decoder_blocks=2,
    ),
}


def speech_like(seconds: float, sr: int = 16000, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * sr)
    t = torch.arange(n) / sr
    f0 = 120 + 60 * torch.sin(2 * math.pi * 0.7 * t)
    phase = 2 * math.pi * torch.cumsum(f0, 0) / sr
    wav = torch.stack([torch.sin(k * phase) / k for k in range(1, 6)]).sum(0) * 0.2
    wav[n // 3 : n // 2] = 0.01 * torch.randn(n // 2 - n // 3, generator=g)
    return wav


@torch.no_grad()
def main() -> None:
    out_dir = ROOT / "stream_vc" / "core" / "tests" / "fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)
    source = speech_like(1.0)
    reference = speech_like(0.8, seed=1) * 0.7
    for arch, kw in SMALL.items():
        torch.manual_seed(0)
        model = StreamVC(**kw).eval()
        # Give the zero-initialized FiLM layers non-trivial weights.
        for name, p in model.named_parameters():
            if "film" in name:
                p.normal_(0, 0.05)
        spk = model.speaker_embedding(reference[None])
        latent = model.content_encoder(source[None])
        feats = model.pitch(source[None], "running")
        offline, _ = model(source[None], spk, whitening="utterance")
        running, _ = model(source[None], spk, whitening="running")
        streamed = {}
        for frames in (1, 3):
            chunk = frames * HOP
            n = -(-source.shape[0] // chunk) * chunk
            x = torch.nn.functional.pad(source, (0, n - source.shape[0]))[None]
            with streaming(model):
                pieces = [
                    model(x[:, i : i + chunk], spk)[0] for i in range(0, n, chunk)
                ]
            streamed[f"test.stream{frames}"] = torch.cat(pieces, -1)[0]
        extra = {
            "test.source": source,
            "test.reference": reference,
            "test.speaker": spk[0],
            "test.latent": latent[0],
            "test.pitch": feats[0],
            "test.offline": offline[0],
            "test.running": running[0],
            "test.resample_44k": resample(source[:4410], 16000, 44100),
            "test.resample_48k_16k": resample(
                resample(source, 16000, 48000), 48000, 16000
            ),
            **streamed,
        }
        hp = dict(kw, num_units=100, lookahead=2, use_f0=True, sample_rate=16000)
        path = out_dir / f"tiny_{arch}.safetensors"
        save_safetensors(
            model, hp, str(path), {k: v.float().contiguous() for k, v in extra.items()}
        )
        print("wrote", path)


if __name__ == "__main__":
    main()
