"""Training entry point.

Usage:
    python train.py fit -c configs/streamvc_small.yaml
    python train.py fit -c configs/streamvc_paper.yaml
    python train.py fit -c configs/streamvc_small.yaml --data.train_dir=/path/to/wavs

Resume an interrupted run (model, optimizers and step are restored):
    python train.py fit -c <same config.yaml> --ckpt_path <run>/checkpoints/last.ckpt
Ctrl+C saves <checkpoints>/interrupted.ckpt before exiting (see utils/callbacks.py).

Only prepare the data (audio header index + HuBERT k-means pseudo-label
centroids, model.kmeans_path), without training:
    python train.py cache -c configs/streamvc_small.yaml
"""

import io
import sys

import torch
from pytorch_lightning.cli import LightningCLI

from dataloaders import StreamVCDataModule
from models import StreamVCModule
from utils.callbacks import GpuMemoryGuard, GracefulStop, ValidationOptional

# The data module fits k-means with the model's teacher settings.
LINKED = (
    "sample_rate",
    "teacher_name",
    "teacher_layer",
    "num_units",
    "kmeans_path",
    "kmeans_frames",
)


class StreamVCCLI(LightningCLI):
    def add_arguments_to_parser(self, parser) -> None:
        for name in LINKED:
            parser.link_arguments(f"model.{name}", f"data.{name}")


def main() -> None:
    # Windows consoles may default to cp932/cp1252, which cannot print the
    # progress bar's unicode characters. Force UTF-8 for stdout/stderr.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # Use TF32 tensor cores for float32 matmuls / convolutions on Ampere+ GPUs.
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    if len(sys.argv) > 1 and sys.argv[1] == "cache":
        build_cache(sys.argv[2:])
        return
    StreamVCCLI(
        StreamVCModule,
        StreamVCDataModule,
        save_config_kwargs={"overwrite": True},
        # Added on top of the callbacks listed in the YAML: GracefulStop saves
        # interrupted.ckpt on Ctrl+C or when the web UI requests a stop;
        # ValidationOptional keeps checkpoints working without a val set.
        # GpuMemoryGuard warns when GPU memory spills to system RAM (Windows).
        trainer_defaults={
            "callbacks": [GracefulStop(), ValidationOptional(), GpuMemoryGuard()]
        },
    )


def build_cache(args: list[str]) -> None:
    """Parse the same config as `fit` and run only the data preparation."""
    cli = StreamVCCLI(
        StreamVCModule,
        StreamVCDataModule,
        args=args,
        run=False,
        save_config_callback=None,
    )
    dm = cli.datamodule
    dm.prepare_data()  # k-means centroids
    dm.setup("fit")  # audio header index of every folder
    print(
        f"[cache] ready: {len(dm.train_dataset)} training files, "
        f"{len(dm.val_dataset) if dm.val_dataset else 0} validation files",
        flush=True,
    )


# The guard is required on Windows: DataLoader workers are started with
# "spawn" and re-import this file.
if __name__ == "__main__":
    main()
