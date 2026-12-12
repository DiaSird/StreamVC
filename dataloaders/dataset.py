"""Training examples for StreamVC: a source segment plus a speaker reference.

StreamVC is trained as a reconstruction task: the decoder rebuilds the
source segment from its content latent, its f0 / energy and a speaker
embedding. The embedding comes from a second window of the same file, so the
speaker encoder learns the voice rather than copying the exact segment.

Both windows are drawn anew every time an item is requested (training), or
fixed (validation: the first `segment_seconds` and the last `ref_seconds`).
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from dataloaders.index import scan_audio
from utils.audio import load_audio_segment, to_mono
from utils.resample import resample

HOP = 320


class VoiceDataset(Dataset):
    """
    Args:
        root: Directory (or list of directories) searched recursively for
            .wav/.flac/.ogg/.mp3 files.
        sample_rate: Model rate (16000).
        segment_seconds: Source segment length, rounded down to 20 ms frames.
            Shorter files are skipped.
        ref_seconds: Longest speaker reference. Shorter files give a shorter
            reference, zero-padded; `ref_length` holds the real length.
        random_crop: Random windows (training) or fixed ones (validation).
        use_index_cache: Keep a header index file in every root.
    """

    def __init__(
        self,
        root: str | Path | Sequence[str | Path],
        sample_rate: int = 16000,
        segment_seconds: float = 1.28,
        ref_seconds: float = 3.0,
        random_crop: bool = True,
        use_index_cache: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.segment = max(HOP, int(segment_seconds * sample_rate) // HOP * HOP)
        self.ref = max(HOP, int(ref_seconds * sample_rate) // HOP * HOP)
        self.random_crop = random_crop

        roots = [root] if isinstance(root, (str, Path)) else list(root)
        paths, frames, rates = [], [], []
        # Roots are independent (often separate folders / disks): scan them in parallel.
        with ThreadPoolExecutor(max(1, len(roots))) as pool:
            scans = list(
                pool.map(lambda r: scan_audio(r, use_cache=use_index_cache), roots)
            )
        for p, f, sr in scans:
            paths += p
            frames.append(f)
            rates.append(sr)

        frames = np.concatenate(frames) if frames else np.zeros(0, np.int64)
        rates = np.concatenate(rates) if rates else np.zeros(0, np.int32)
        keep = (rates > 0) & (frames * sample_rate >= self.segment * rates.clip(1))

        # numpy columns keep the dataset cheap to pickle for worker processes.
        self.paths = [p for p, k in zip(paths, keep) if k]
        self.num_samples = frames[keep]
        self.file_rates = rates[keep]

        if not self.paths:
            raise FileNotFoundError(
                f"No audio files of at least {self.segment / sample_rate:.2f}s under {root}"
            )

    def __len__(self) -> int:
        return len(self.paths)

    def _read(self, index: int, start: int, length: int) -> torch.Tensor:
        """`length` model-rate samples from model-rate position `start`."""
        rate = int(self.file_rates[index])
        f_start = int(start * rate / self.sample_rate)
        f_len = int(np.ceil(length * rate / self.sample_rate)) + 1
        wav, rate = load_audio_segment(self.paths[index], f_start, f_len)
        wav = resample(to_mono(wav), rate, self.sample_rate)[:length]
        return F.pad(wav, (0, length - wav.shape[-1]))

    def load_full(self, index: int) -> torch.Tensor:
        """The whole file as a mono model-rate waveform."""
        wav, rate = load_audio_segment(self.paths[index])
        return resample(to_mono(wav), rate, self.sample_rate)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        total = int(self.num_samples[index] * self.sample_rate / self.file_rates[index])
        seg_len, ref_len = self.segment, min(self.ref, total // HOP * HOP)

        if self.random_crop:
            seg_start = int(torch.randint(0, total - seg_len + 1, (1,)))
            ref_start = int(torch.randint(0, total - ref_len + 1, (1,)))
        else:
            seg_start, ref_start = 0, total - ref_len

        wav = self._read(index, seg_start, seg_len)
        ref = self._read(index, ref_start, ref_len)

        return {
            "wav": wav,
            "ref": F.pad(ref, (0, self.ref - ref_len)),
            "ref_length": torch.tensor(ref_len),
        }
