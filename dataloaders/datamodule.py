"""LightningDataModule: audio folders -> (source segment, speaker reference) batches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from dataloaders.dataset import VoiceDataset


class StreamVCDataModule(pl.LightningDataModule):
    """
    Args:
        train_dir: Folder or list of folders of training audio (recursive).
        val_dir: Folder(s) of validation audio. None, missing folders or
            folders without audio disable validation.
        sample_rate: Model rate (paper: 16 kHz).
        segment_seconds: Length of a training segment (multiple of 20 ms).
        ref_seconds: Longest speaker reference (another window of the same file).
        val_segment_seconds: Segment length for validation (first N seconds).
        batch_size: Examples per batch (paper: 128).
        num_workers: DataLoader worker processes (decode + resample).
        use_index_cache: Store a header index in each folder for fast restarts.
        kmeans_path / teacher_name / teacher_layer / num_units / kmeans_frames:
            Pseudo-label setup, linked from the model by train.py. When the
            k-means file is missing, `prepare_data` fits it on the training
            audio (paper: LibriTTS train-clean-100) before training starts.
    """

    def __init__(
        self,
        train_dir: str | list[str],
        val_dir: str | list[str] | None = None,
        sample_rate: int = 16000,
        segment_seconds: float = 1.28,
        ref_seconds: float = 3.0,
        val_segment_seconds: float = 2.56,
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = True,
        use_index_cache: bool = True,
        kmeans_path: str = "outputs/kmeans/hubert_base_l7_k100.pt",
        teacher_name: str = "facebook/hubert-base-ls960",
        teacher_layer: int = 7,
        num_units: int = 100,
        kmeans_frames: int = 1_000_000,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.sample_rate = sample_rate
        self.train_dataset: VoiceDataset | None = None
        self.val_dataset: VoiceDataset | None = None

    @staticmethod
    def _as_list(dirs: str | list[str] | None) -> list[str]:
        if not dirs:
            return []
        return [dirs] if isinstance(dirs, str) else [str(d) for d in dirs]

    # ----------------------------------------------------------- k-means
    def prepare_data(self) -> None:
        """Fit the pseudo-label k-means once (skipped when the file exists)."""
        h: Any = self.hparams
        if Path(h.kmeans_path).is_file():
            return
        from utils.teacher import Teacher, fit_kmeans

        dataset = VoiceDataset(
            self._as_list(h.train_dir),
            h.sample_rate,
            0.02,
            random_crop=False,
            use_index_cache=h.use_index_cache,
        )
        print(
            f"[kmeans] fitting {h.num_units} centroids on {h.teacher_name} layer "
            f"{h.teacher_layer} ({len(dataset)} files, up to {h.kmeans_frames} frames)",
            flush=True,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        teacher = Teacher(h.teacher_name, h.teacher_layer, device)
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))

        def waveforms():
            for i in order.tolist():
                yield dataset.load_full(i)

        fit_kmeans(teacher, waveforms(), h.kmeans_path, h.num_units, h.kmeans_frames)
        del teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------------------------------------------------- datasets
    def setup(self, stage: str | None = None) -> None:
        h: Any = self.hparams
        if stage in ("fit", None) and self.train_dataset is None:
            self.train_dataset = VoiceDataset(
                self._as_list(h.train_dir),
                h.sample_rate,
                h.segment_seconds,
                h.ref_seconds,
                random_crop=True,
                use_index_cache=h.use_index_cache,
            )
        if stage in ("fit", "validate", None) and self.val_dataset is None:
            self.val_dataset = self._optional_val_dataset()

    def _optional_val_dataset(self) -> VoiceDataset | None:
        h: Any = self.hparams
        dirs = self._as_list(h.val_dir)
        if not dirs:
            return None
        if not any(Path(d).is_dir() for d in dirs):
            print(
                f"[data] val_dir {h.val_dir!r} not found: training without validation",
                flush=True,
            )
            return None
        try:
            return VoiceDataset(
                dirs,
                h.sample_rate,
                h.val_segment_seconds,
                h.ref_seconds,
                random_crop=False,
                use_index_cache=h.use_index_cache,
            )
        except FileNotFoundError:
            print(
                f"[data] no usable audio in val_dir {h.val_dir!r}: training without validation",
                flush=True,
            )
            return None

    def _loader(self, dataset, shuffle: bool) -> DataLoader:
        h: Any = self.hparams
        return DataLoader(
            dataset,
            batch_size=h.batch_size,
            shuffle=shuffle,
            drop_last=shuffle,
            num_workers=h.num_workers,
            pin_memory=h.pin_memory,
            persistent_workers=h.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader | list:
        # An empty list tells Lightning there is no validation set.
        return self._loader(self.val_dataset, shuffle=False) if self.val_dataset else []
