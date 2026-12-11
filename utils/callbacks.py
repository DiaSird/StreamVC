"""Training callbacks that make long runs safe to interrupt and resume."""

from __future__ import annotations

import os
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

INTERRUPTED_NAME = "interrupted.ckpt"


class GracefulStop(pl.Callback):
    """Save a checkpoint and stop cleanly instead of losing progress.

    Triggers:
      - Ctrl+C (KeyboardInterrupt) in the terminal.
      - A "stop file" appearing. The web UI sets the environment variable
        STREAMVC_STOP_FILE to a path and creates that file to request a stop.

    The checkpoint is written as `interrupted.ckpt` next to the other
    checkpoints. Resume with:
        python train.py fit -c <config.yaml> --ckpt_path <.../interrupted.ckpt>
    It contains the model, optimizer, LR scheduler and step counter.
    """

    ENV_VAR = "STREAMVC_STOP_FILE"

    def __init__(self, check_every_n_steps: int = 5) -> None:
        self.check_every_n_steps = check_every_n_steps
        stop_file = os.environ.get(self.ENV_VAR)
        self.stop_file = Path(stop_file) if stop_file else None

    @staticmethod
    def checkpoint_path(trainer: pl.Trainer) -> Path:
        callback = trainer.checkpoint_callback
        if isinstance(callback, ModelCheckpoint) and callback.dirpath:
            return Path(callback.dirpath) / INTERRUPTED_NAME
        return Path(trainer.default_root_dir) / "checkpoints" / INTERRUPTED_NAME

    def save(self, trainer: pl.Trainer) -> None:
        path = self.checkpoint_path(trainer)
        path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(path))
        print(f"[GracefulStop] saved {path} at step {trainer.global_step}", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if self.stop_file is None or trainer.global_step % self.check_every_n_steps:
            return
        if self.stop_file.exists():
            self.stop_file.unlink(missing_ok=True)
            self.save(trainer)
            trainer.should_stop = True

    def on_exception(self, trainer, pl_module, exception: BaseException) -> None:
        if isinstance(exception, KeyboardInterrupt) and trainer.global_step > 0:
            self.save(trainer)


class ValidationOptional(pl.Callback):
    """Keep checkpointing working when the run has no validation set.

    A ModelCheckpoint that monitors "val/..." would never find its metric
    without validation, so it would never save. In that case it is switched
    to "save the newest checkpoint" (monitor=None, save_top_k=1).
    """

    def setup(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str
    ) -> None:
        datamodule = getattr(trainer, "datamodule", None)
        if stage != "fit" or getattr(datamodule, "val_dataset", True) is not None:
            return
        for callback in trainer.checkpoint_callbacks:
            if not isinstance(callback, ModelCheckpoint):
                continue
            monitor = callback.monitor
            if monitor and monitor.startswith("val"):
                print(
                    f"[ValidationOptional] no validation set: ModelCheckpoint(monitor={monitor!r})"
                    " now keeps the newest checkpoint instead",
                    flush=True,
                )
                callback.monitor = None
                callback.save_top_k = 1
                # Normally it saves after validation; without one, save at epoch end.
                callback._save_on_train_epoch_end = True


class GpuMemoryGuard(pl.Callback):
    """Warn when training uses (nearly) all GPU memory.

    On Windows the NVIDIA driver does not raise an out-of-memory error by
    default: allocations beyond the GPU memory spill to system RAM, and a
    step becomes ~40x slower (RTX 3060 6 GB: 151 ms -> 6250 ms). This
    callback logs the peak memory and prints a warning once when the peak
    reserved memory passes `warn_fraction` of the GPU. Fix it with a smaller
    data.batch_seconds / batch_size (use trainer.accumulate_grad_batches for
    a larger effective batch), or set "CUDA - Sysmem Fallback Policy" to
    "Prefer No Sysmem Fallback" in the NVIDIA Control Panel to get a clear
    out-of-memory error instead.
    """

    def __init__(
        self, warn_fraction: float = 0.92, log_every_n_steps: int = 50
    ) -> None:
        self.warn_fraction = warn_fraction
        self.log_every_n_steps = log_every_n_steps
        self.warned = False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        import torch

        if not torch.cuda.is_available() or pl_module.device.type != "cuda":
            return
        step = trainer.global_step
        if step % self.log_every_n_steps and step > 20:
            return
        device = pl_module.device
        total = torch.cuda.get_device_properties(device).total_memory
        peak = torch.cuda.max_memory_reserved(device)
        pl_module.log(
            "gpu/peak_reserved_gb", peak / 2**30, on_step=True, on_epoch=False
        )
        if not self.warned and peak > self.warn_fraction * total:
            self.warned = True
            print(
                f"[gpu] peak reserved memory {peak / 2**30:.2f} GB of {total / 2**30:.2f} GB. "
                "If steps are slow, memory is spilling to system RAM: lower "
                "data.batch_seconds (or batch_size) and raise trainer.accumulate_grad_batches.",
                flush=True,
            )
