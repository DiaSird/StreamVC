"""LightningModule: StreamVC GAN training (paper Section 2.3).

Generator loss = lambda_adv * adversarial + lambda_feat * feature
               + lambda_rec * multi-scale mel reconstruction
               + lambda_ce * content cross-entropy (HuBERT pseudo-labels).
The first three weights follow SoundStream (1, 100, 1), as in the paper.

Optimizer: the paper inherits SoundStream's Adam (lr 1e-4, betas (0.5, 0.9),
no weight decay); AdamW with weight_decay=0 is the same update. StreamVC-v2
configs use AdamW (decoupled weight decay on matrices / conv kernels only,
not on biases, norms, layer scales or weight-norm gains) with a warm-up and
cosine learning-rate decay, stepped once per batch.

Timing: output frame t is compared with input frame t - lookahead (paper:
2 frames), and the content encoder's frame t predicts the pseudo-label of
frame t - lookahead as well.

Manual optimization (generator and discriminator alternate). Lightning's
`global_step` counts optimizer steps, so one batch = 2 steps once the
discriminator is active (`disc_start` batches); `trainer.max_steps`,
checkpoint names and the Runs list use these steps, while the `step`
column of metrics.csv (and the web UI chart) counts batches.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from models.discriminators import Discriminators
from models.losses import MultiScaleMelLoss, discriminator_loss, generator_losses
from models.streamvc import StreamVC

if TYPE_CHECKING:
    from pytorch_lightning.core.optimizer import LightningOptimizer

    from utils.teacher import Teacher


class StreamVCModule(pl.LightningModule):
    """
    Args (model, paper values as defaults):
        content_channels, content_dim: Content encoder C / D (64 / 64).
        speaker_channels, speaker_dim: Speaker encoder C / D (32 / 64).
        decoder_channels: Decoder C (40).
        lookahead: Frames between input and the output it is paired with (2).
        use_f0: Whitened f0 + energy side information (on).

    Args (pseudo-labels, used only during training):
        teacher_name, teacher_layer: SSL model and layer (HuBERT-Base, 7).
        num_units: k-means clusters (100).
        kmeans_path: Centroid file; fitted on the training data if missing.
        kmeans_frames: 20 ms frames used to fit k-means.

    Args (losses and optimization):
        architecture: "v1" (paper) or "v2" (ConvNeXt encoders + iSTFT decoder).
        encoder_blocks, decoder_blocks, speaker_heads, istft_n_fft, istft_hop:
            v2 network settings (see models/streamvc.py).
        lambda_adv, lambda_feat, lambda_rec, lambda_ce: Loss weights.
        disc_start: Batches trained with reconstruction + content loss only
            before the discriminator starts (0 = from the beginning).
        lr_g, lr_d, betas: Adam settings (SoundStream: 1e-4, (0.5, 0.9)).
        optimizer: "adam" (paper) or "adamw".
        weight_decay: AdamW decoupled weight decay (only with "adamw").
        lr_schedule: "constant" (paper) or "cosine" (linear warm-up, then
            cosine decay to lr_min_ratio * lr at lr_decay_batches).
        warmup_batches, lr_decay_batches, lr_min_ratio: Schedule settings.
        grad_clip: Gradient norm clipping (null = off).
        wave_scales, stft_ffts: v1 discriminators (MelGAN waveform, STFT).
        mpd_periods, mrd_ffts: v2 discriminators (HiFi-GAN multi-period,
            multi-resolution spectrogram); empty = off.
    """

    def __init__(
        self,
        content_channels: int = 64,
        content_dim: int = 64,
        speaker_channels: int = 32,
        speaker_dim: int = 64,
        decoder_channels: int = 40,
        lookahead: int = 2,
        use_f0: bool = True,
        sample_rate: int = 16000,
        architecture: str = "v1",
        encoder_blocks: int = 6,
        decoder_blocks: int = 8,
        speaker_heads: int = 4,
        istft_n_fft: int = 320,
        istft_hop: int = 80,
        teacher_name: str = "facebook/hubert-base-ls960",
        teacher_layer: int = 7,
        num_units: int = 100,
        kmeans_path: str = "outputs/kmeans/hubert_base_l7_k100.pt",
        kmeans_frames: int = 1_000_000,
        lambda_adv: float = 1.0,
        lambda_feat: float = 100.0,
        lambda_rec: float = 1.0,
        lambda_ce: float = 1.0,
        disc_start: int = 0,
        lr_g: float = 1e-4,
        lr_d: float = 1e-4,
        betas: tuple[float, float] = (0.5, 0.9),
        optimizer: str = "adam",
        weight_decay: float = 0.0,
        lr_schedule: str = "constant",
        warmup_batches: int = 0,
        lr_decay_batches: int = 0,
        lr_min_ratio: float = 0.0,
        grad_clip: float | None = 10.0,
        wave_scales: int = 3,
        stft_ffts: tuple[int, ...] = (1024, 512, 256),
        mpd_periods: tuple[int, ...] = (),
        mrd_ffts: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.automatic_optimization = False
        self.model = StreamVC(
            content_channels=content_channels,
            content_dim=content_dim,
            speaker_channels=speaker_channels,
            speaker_dim=speaker_dim,
            decoder_channels=decoder_channels,
            num_units=num_units,
            lookahead=lookahead,
            use_f0=use_f0,
            sample_rate=sample_rate,
            architecture=architecture,
            encoder_blocks=encoder_blocks,
            decoder_blocks=decoder_blocks,
            speaker_heads=speaker_heads,
            istft_n_fft=istft_n_fft,
            istft_hop=istft_hop,
        )

        if optimizer not in ("adam", "adamw"):
            raise ValueError(f"optimizer must be 'adam' or 'adamw', not {optimizer!r}")
        if lr_schedule not in ("constant", "cosine"):
            raise ValueError(
                f"lr_schedule must be 'constant' or 'cosine', not {lr_schedule!r}"
            )
        if lr_schedule == "cosine" and lr_decay_batches <= warmup_batches:
            raise ValueError("lr_decay_batches must be larger than warmup_batches")

        self.discriminator = Discriminators(
            wave_scales,
            stft_ffts=tuple(stft_ffts),
            mpd_periods=tuple(mpd_periods),
            mrd_ffts=tuple(mrd_ffts),
        )
        self.mel_loss = MultiScaleMelLoss(sample_rate)
        self._teacher: Teacher | None = None  # created in on_fit_start; never saved
        self.batches_seen = 0

    # ---------------------------------------------------------------- teacher
    def on_fit_start(self) -> None:
        from utils.teacher import Teacher

        h: Any = self.hparams
        datamodule = getattr(self.trainer, "datamodule", None)
        data_sr = getattr(datamodule, "sample_rate", h.sample_rate)

        if data_sr != h.sample_rate:
            raise ValueError(
                f"data.sample_rate={data_sr}, model.sample_rate={h.sample_rate}"
            )
        if self._teacher is None:
            self._teacher = Teacher(h.teacher_name, h.teacher_layer, self.device)
            self._teacher.load_kmeans(h.kmeans_path)

        self._teacher.to(self.device)

    def on_validation_start(self) -> None:
        if self._teacher is None:  # trainer.validate() without fit
            self.on_fit_start()

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["batches_seen"] = self.batches_seen

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        self.batches_seen = checkpoint.get("batches_seen", 0)

    # ---------------------------------------------------------------- forward
    def run(self, batch: dict) -> dict:
        """Generator pass plus everything the losses need."""
        h: Any = self.hparams
        wav, la = batch["wav"], h.lookahead
        delay = la * self.model.hop
        if self._teacher is None:
            raise RuntimeError("the pseudo-label teacher is loaded in on_fit_start")

        labels = self._teacher.labels(wav)  # (B, T)
        speaker = self.model.speaker_embedding(batch["ref"], batch["ref_length"])
        out, logits = self.model(wav, speaker)

        target_logits = logits[:, la:] if la else logits
        target_labels = labels[:, : labels.shape[1] - la]

        ce = F.cross_entropy(
            target_logits.flatten(0, 1).float(), target_labels.flatten()
        )
        acc = (target_logits.argmax(-1) == target_labels).float().mean()

        return {
            "real": wav[:, : wav.shape[1] - delay],
            "fake": out[:, delay:],
            "ce": ce,
            "acc": acc,
        }

    # --------------------------------------------------------------- training
    def training_step(self, batch: dict, batch_idx: int) -> None:
        h: Any = self.hparams
        opt_g, opt_d = cast("list[LightningOptimizer]", self.optimizers())
        r = self.run(batch)
        adversarial = self.batches_seen >= h.disc_start
        bs = batch["wav"].shape[0]

        if adversarial:
            d_real = self.discriminator(r["real"])
            d_fake = self.discriminator(r["fake"].detach())
            d_loss = discriminator_loss(d_real, d_fake)
            opt_d.zero_grad(set_to_none=True)
            self.manual_backward(d_loss)
            self._clip(opt_d)
            opt_d.step()
            self.log("train/d_loss", d_loss, batch_size=bs)

        rec = self.mel_loss(r["fake"], r["real"])
        g_loss = h.lambda_rec * rec + h.lambda_ce * r["ce"]

        if adversarial:
            adv, feat = generator_losses(
                self.discriminator(r["real"]), self.discriminator(r["fake"])
            )
            g_loss = g_loss + h.lambda_adv * adv + h.lambda_feat * feat
            self.log("train/g_adv", adv, batch_size=bs)
            self.log("train/feat", feat, batch_size=bs)

        opt_g.zero_grad(set_to_none=True)
        self.manual_backward(g_loss)
        self._clip(opt_g)
        opt_g.step()

        self.batches_seen += 1
        schedulers = self.lr_schedulers()
        if isinstance(schedulers, list):  # [generator, discriminator]
            schedulers[0].step()  # type: ignore[call-arg]
            if adversarial:  # the discriminator schedule starts at disc_start
                schedulers[1].step()  # type: ignore[call-arg]

        self.log("train/loss", rec, prog_bar=True, batch_size=bs)
        self.log("train/acc", r["acc"], prog_bar=True, batch_size=bs)
        self.log("train/ce", r["ce"], batch_size=bs)
        self.log("train/g_loss", g_loss, batch_size=bs)
        self.log("train/lr", opt_g.param_groups[0]["lr"], batch_size=bs)

    def _clip(self, optimizer) -> None:
        h: Any = self.hparams
        if h.grad_clip:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=h.grad_clip,
                gradient_clip_algorithm="norm",
            )

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        r = self.run(batch)
        bs = batch["wav"].shape[0]
        rec = self.mel_loss(r["fake"], r["real"])
        self.log("val/loss", rec, prog_bar=True, batch_size=bs, sync_dist=True)
        self.log("val/acc", r["acc"], batch_size=bs, sync_dist=True)
        self.log("val/ce", r["ce"], batch_size=bs, sync_dist=True)

    # -------------------------------------------------------------- optimizer
    def _optimizer(self, module: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
        h: Any = self.hparams
        betas = tuple(h.betas)
        if h.optimizer == "adam":
            return torch.optim.Adam(module.parameters(), lr=lr, betas=betas)

        # No decay on 1-D tensors (biases, norms, layer scales), weight-norm
        # magnitudes and FiLM layers: decaying those shrinks the output scale
        # or pulls the speaker conditioning towards zero.
        decay, no_decay = [], []
        for name, p in module.named_parameters():
            keep = p.ndim <= 1 or name.endswith("original0") or "film" in name
            (no_decay if keep else decay).append(p)

        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": h.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
        )

    def _lr_factor(self, batch: int) -> float:
        h: Any = self.hparams
        if batch < h.warmup_batches:
            return (batch + 1) / h.warmup_batches

        progress = min(
            1.0, (batch - h.warmup_batches) / (h.lr_decay_batches - h.warmup_batches)
        )
        return h.lr_min_ratio + (1 - h.lr_min_ratio) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    def configure_optimizers(self):
        h: Any = self.hparams
        opt_g = self._optimizer(self.model, h.lr_g)
        opt_d = self._optimizer(self.discriminator, h.lr_d)
        if h.lr_schedule == "constant":
            return [opt_g, opt_d]

        # Stepped once per batch in training_step (manual optimization).
        schedulers = [
            torch.optim.lr_scheduler.LambdaLR(o, self._lr_factor)
            for o in (opt_g, opt_d)
        ]

        return [opt_g, opt_d], schedulers
