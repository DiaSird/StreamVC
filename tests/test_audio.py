import math
import time

import pytest

import numpy as np
import soundfile as sf
import torch

from dataloaders.dataset import VoiceDataset
from utils.resample import resample


def peak_frequency(wav: torch.Tensor, sr: int) -> float:
    spectrum = torch.fft.rfft(wav).abs()
    return float(spectrum.argmax()) * sr / wav.shape[-1]


def test_resample_keeps_frequency_and_length():
    sr_in, sr_out, n = 16000, 24000, 16000
    t = torch.arange(n) / sr_in
    wav = torch.sin(2 * math.pi * 440 * t)
    out = resample(wav, sr_in, sr_out)
    assert out.shape[-1] == math.ceil(n * sr_out / sr_in)
    assert abs(peak_frequency(out, sr_out) - 440) < 2
    # Interior amplitude is preserved (DC gain normalised to 1).
    assert abs(out[2000:-2000].abs().max().item() - 1.0) < 0.02


def test_resample_identity():
    wav = torch.randn(3, 100)
    assert resample(wav, 24000, 24000) is wav


def write_wav(path, seconds, sr, channels=1):
    data = np.random.uniform(-0.5, 0.5, size=(int(seconds * sr), channels)).astype(
        "float32"
    )
    sf.write(str(path), data, sr)


def test_dataset_segments_and_references(tmp_path):
    write_wav(tmp_path / "a.wav", 3.0, 24000, channels=2)  # stereo, 24 kHz
    (tmp_path / "sub").mkdir()
    write_wav(tmp_path / "sub" / "b.flac", 2.0, 16000)  # nested, FLAC
    write_wav(tmp_path / "short.wav", 0.5, 16000)  # shorter than a segment -> skipped
    ds = VoiceDataset(tmp_path, segment_seconds=1.28, ref_seconds=2.5)
    assert len(ds) == 2
    for _ in range(10):
        for i in range(len(ds)):
            item = ds[i]
            assert item["wav"].shape == (20480,)
            assert item["ref"].shape == (40000,)
            n = int(item["ref_length"])
            assert n % 320 == 0 and n <= 40000
            assert item["ref"][n:].abs().sum() == 0
    # b.flac (2 s) gives a 2 s reference padded to 2.5 s.
    lengths = sorted(int(ds[i]["ref_length"]) for i in range(len(ds)))
    assert lengths == [32000, 40000]


def test_dataset_fixed_windows(tmp_path):
    write_wav(tmp_path / "a.wav", 3.0, 16000)
    ds = VoiceDataset(tmp_path, segment_seconds=1.0, ref_seconds=1.0, random_crop=False)
    a, b = ds[0], ds[0]
    assert torch.equal(a["wav"], b["wav"]) and torch.equal(a["ref"], b["ref"])
    full = ds.load_full(0)
    assert torch.allclose(a["wav"], full[:16000]) and torch.allclose(
        a["ref"], full[-16000:]
    )


def test_datamodule_batches(tmp_path):
    from dataloaders.datamodule import StreamVCDataModule

    for name in ("train", "val"):
        (tmp_path / name).mkdir()
        for i in range(3):
            write_wav(
                tmp_path / name / f"{i}.wav", 2.0 if name == "train" else 3.0, 16000
            )
    (tmp_path / "km.pt").write_bytes(b"x")  # prepare_data skips an existing file
    dm = StreamVCDataModule(
        str(tmp_path / "train"),
        str(tmp_path / "val"),
        batch_size=2,
        num_workers=0,
        kmeans_path=str(tmp_path / "km.pt"),
    )
    dm.prepare_data()
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    assert batch["wav"].shape == (2, 20480) and batch["ref"].shape == (2, 48000)
    val = next(iter(dm.val_dataloader()))
    assert val["wav"].shape == (2, 40960)
    dm = StreamVCDataModule(str(tmp_path / "train"), str(tmp_path / "missing"))
    dm.setup("fit")
    assert dm.val_dataset is None and dm.val_dataloader() == []


def test_index_cache_picks_up_new_and_changed_files(tmp_path):
    from dataloaders.index import MANIFEST_NAME

    write_wav(tmp_path / "a.wav", 2.0, 24000)
    write_wav(tmp_path / "short.wav", 0.5, 24000)
    assert len(VoiceDataset(tmp_path, segment_seconds=1.0)) == 1
    assert (tmp_path / MANIFEST_NAME).is_file()

    # Warm cache: a new file is indexed, the short one is still skipped,
    # and the unfiltered manifest also serves a min_duration=0 dataset.
    write_wav(tmp_path / "sub_b.wav", 1.5, 16000)
    ds = VoiceDataset(tmp_path, segment_seconds=1.0)
    assert len(ds) == 2
    assert sorted(int(r) for r in ds.file_rates) == [16000, 24000]
    assert len(VoiceDataset(tmp_path, segment_seconds=0.02)) == 3

    # A replaced file (removed and written again: the folder changes) is
    # re-read instead of served from cache. Rewriting a file in place is not
    # noticed by design (see dataloaders/index.py); use_index_cache=False is.
    (tmp_path / "short.wav").unlink()
    time.sleep(0.05)
    write_wav(tmp_path / "short.wav", 3.0, 24000)
    assert len(VoiceDataset(tmp_path, segment_seconds=1.0)) == 3


def test_dataset_accepts_multiple_roots(tmp_path):
    for name in ("x", "y"):
        (tmp_path / name).mkdir()
        write_wav(tmp_path / name / "a.wav", 1.5, 24000)
    ds = VoiceDataset([tmp_path / "x", tmp_path / "y", tmp_path / "missing"])
    assert len(ds) == 2


def test_index_refresh_tracks_changes(tmp_path):
    """The directory-mtime fast path still sees added, removed and changed files."""
    import os
    import time

    import numpy as np
    import soundfile as sf

    from dataloaders import index as ix

    def write(rel, seconds):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.zeros(int(16000 * seconds), np.float32), 16000)

    def scan():
        ix._MEMO.clear()
        paths, frames, _ = ix.scan_audio(tmp_path)
        return {
            os.path.relpath(p, tmp_path).replace(os.sep, "/"): int(n)
            for p, n in zip(paths, frames)
        }

    write("a/1.wav", 1.0)
    write("a/b/2.wav", 0.5)
    assert scan() == {"a/1.wav": 16000, "a/b/2.wav": 8000}
    assert (tmp_path / ix.MANIFEST_NAME).read_text().startswith("# streamvc-index v2")

    time.sleep(0.05)  # distinct directory mtimes
    write("a/b/3.wav", 0.25)  # added to an existing dir
    write("c/d/4.wav", 0.1)  # new subtree
    (tmp_path / "a/1.wav").unlink()  # removed
    assert scan() == {"a/b/2.wav": 8000, "a/b/3.wav": 4000, "c/d/4.wav": 1600}

    # Same process, unchanged manifest: memoized result.
    first = ix.scan_audio(tmp_path)
    assert ix.scan_audio(tmp_path) is first
