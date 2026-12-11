"""Audio file I/O built only on soundfile + torch (no torchaudio)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from utils.resample import resample

# File extensions that libsndfile (the backend of soundfile) can decode.
# MP3 needs libsndfile >= 1.1 (Common Voice ships MP3).
AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")


def get_audio_info(path: str | Path) -> tuple[int, int]:
    """Return (num_samples, sample_rate) by reading only the file header."""
    info = sf.info(str(path))
    return info.frames, info.samplerate


def load_audio_segment(
    path: str | Path, start: int = 0, num_samples: int = -1
) -> tuple[torch.Tensor, int]:
    """Read a segment of an audio file.

    Only the requested samples are read from disk, which makes random
    cropping of long files cheap.

    Args:
        path: Audio file path.
        start: First sample index (in the file's own sample rate).
        num_samples: Number of samples to read. -1 reads until the end.

    Returns:
        waveform: float32 tensor of shape (channels, samples).
        sample_rate: Sample rate of the file.
    """
    stop = None if num_samples < 0 else start + num_samples
    # always_2d=True gives (samples, channels) even for mono files.
    data, sample_rate = sf.read(
        str(path), start=start, stop=stop, dtype="float32", always_2d=True
    )
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))  # (C, S)
    return waveform, sample_rate


def to_mono(waveform: torch.Tensor) -> torch.Tensor:
    """Average all channels: (C, S) -> (S,)."""
    return waveform.mean(dim=0)


def load_audio(path: str | Path, target_sample_rate: int) -> torch.Tensor:
    """Load a whole file as a mono waveform at `target_sample_rate`. Shape (S,)."""
    waveform, sample_rate = load_audio_segment(path)
    return resample(to_mono(waveform), sample_rate, target_sample_rate)


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    """Write a mono waveform (S,) or (1, S) to disk. Format follows the suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = waveform.detach().float().cpu().reshape(-1).clamp(-1.0, 1.0).numpy()
    sf.write(str(path), data, sample_rate)


def find_audio_files(root: str | Path) -> list[Path]:
    """Recursively list audio files under `root`, sorted for reproducibility."""
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS)
