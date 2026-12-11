"""HuBERT pseudo-labels for the content encoder (paper Section 2.3.1).

Soft-VC procedure: features of one transformer layer of a pre-trained
self-supervised model (paper: HuBERT-Base, 7th layer) are clustered with
mini-batch k-means (paper: 100 centroids, from LibriTTS train-clean-100), and
the index of the nearest centroid of every 20 ms frame is the training target.

The teacher is only used while training: the converter itself never runs it,
and its weights are not stored in StreamVC checkpoints.

Any Hugging Face model with a 320-sample hop at 16 kHz and
`output_hidden_states` works, e.g.
* facebook/hubert-base-ls960 (paper; Apache-2.0, English),
* facebook/wav2vec2-xls-r-300m (Apache-2.0, 128 languages incl. Japanese).
`hidden_states[i]` is the output of the i-th transformer layer.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

HOP = 320
# The conv front-end of HuBERT / wav2vec 2.0 has a 400-sample receptive field
# and a 320-sample hop. 40 samples of padding on each side give one teacher
# frame per 20 ms frame, centred on it.
EDGE_PAD = 40


class Teacher:
    """Frozen SSL model + k-means centroids -> per-frame labels. Not an nn.Module
    on purpose, so that it never ends up in a checkpoint."""

    def __init__(
        self,
        name: str = "facebook/hubert-base-ls960",
        layer: int = 7,
        device: str | torch.device = "cpu",
        normalize: bool | None = None,
    ) -> None:
        from transformers import AutoConfig, AutoModel

        self.name, self.layer = name, layer
        self.device = torch.device(device)
        config = AutoConfig.from_pretrained(name)
        if not 1 <= layer <= config.num_hidden_layers:
            raise ValueError(
                f"{name} has layers 1..{config.num_hidden_layers}, got {layer}"
            )
        # Drop the layers above `layer`: they are never used.
        config.num_hidden_layers = layer
        self.model = (
            AutoModel.from_pretrained(name, config=config).to(self.device).eval()
        )
        self.model.requires_grad_(False)
        self.normalize = (
            self._normalize_default(name) if normalize is None else normalize
        )
        self.centroids: torch.Tensor | None = None

    @staticmethod
    def _normalize_default(name: str) -> bool:
        """`do_normalize` of the model's feature extractor (zero mean, unit variance)."""
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(name, "preprocessor_config.json")
            return bool(json.loads(Path(path).read_text()).get("do_normalize", False))
        except Exception:  # noqa: BLE001 - offline / no preprocessor file
            return False

    def to(self, device) -> "Teacher":
        self.device = torch.device(device)
        self.model.to(self.device)
        if self.centroids is not None:
            self.centroids = self.centroids.to(self.device)
        return self

    @torch.no_grad()
    def features(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, L), L a multiple of 320 -> (B, L / 320, dim) float32."""
        x = wav.float().to(self.device)
        if self.normalize:
            x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)
        x = F.pad(x, (EDGE_PAD, EDGE_PAD))
        with torch.autocast(
            self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"
        ):
            out = self.model(x, output_hidden_states=True)
        feats = out.hidden_states[self.layer].float()
        frames = wav.shape[-1] // HOP
        if feats.shape[1] != frames:
            raise RuntimeError(
                f"teacher gave {feats.shape[1]} frames, expected {frames}"
            )
        return feats

    def load_kmeans(self, path: str | Path) -> None:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["teacher"] != self.name or data["layer"] != self.layer:
            raise ValueError(
                f"{path} was fitted on {data['teacher']} layer {data['layer']}, "
                f"not {self.name} layer {self.layer}; delete it to refit"
            )
        if "normalize" in data and bool(data["normalize"]) != self.normalize:
            print(
                f"[teacher] using normalize={data['normalize']} stored with the k-means file",
                flush=True,
            )
            self.normalize = bool(data["normalize"])
        self.centroids = data["centroids"].float().to(self.device)

    @torch.no_grad()
    def labels(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, L) -> nearest-centroid index (B, L / 320) long."""
        if self.centroids is None:
            raise RuntimeError("call load_kmeans() before labels()")
        feats = self.features(wav)
        return torch.cdist(feats, self.centroids[None]).argmin(-1)


@torch.no_grad()
def fit_kmeans(
    teacher: Teacher,
    waveforms,
    out_path: str | Path,
    num_clusters: int = 100,
    max_frames: int = 1_000_000,
    batch_frames: int = 20_000,
    seed: int = 0,
) -> torch.Tensor:
    """Mini-batch k-means (Sculley 2010) over teacher features.

    Args:
        waveforms: Iterable of 1-D 16 kHz waveforms (any length).
        max_frames: Stop after this many 20 ms frames (1M = 5.6 h of audio).
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    centroids: torch.Tensor | None = None
    counts = torch.zeros(num_clusters)
    pending: list[torch.Tensor] = []
    seen = pending_frames = 0

    def update(batch: torch.Tensor) -> None:
        nonlocal centroids, counts
        batch = batch.to(teacher.device)
        if centroids is None:
            # k-means++ initialisation on the first batch.
            idx = [int(torch.randint(len(batch), (1,), generator=g))]
            dist = torch.cdist(batch, batch[idx]).squeeze(1).square()
            for _ in range(num_clusters - 1):
                probs = (dist / dist.sum()).cpu()
                idx.append(int(torch.multinomial(probs, 1, generator=g)))
                dist = torch.minimum(
                    dist, torch.cdist(batch, batch[idx[-1:]]).squeeze(1).square()
                )
            centroids = batch[idx].clone()
            counts = counts.to(batch.device)
        assign = torch.cdist(batch, centroids).argmin(-1)
        for k in assign.unique():
            members = batch[assign == k]
            counts[k] += len(members)
            rate = len(members) / counts[k]
            centroids[k] += rate * (members.mean(0) - centroids[k])

    for wav in waveforms:
        length = wav.shape[-1] // HOP * HOP
        if length < HOP:
            continue
        # 30 s pieces keep the teacher's attention memory small.
        for piece in wav[:length].split(30 * 16000):
            if piece.shape[-1] < HOP:
                continue
            feats = teacher.features(piece[: piece.shape[-1] // HOP * HOP][None])[0]
            pending.append(feats.cpu())
            pending_frames += len(feats)
        if pending_frames >= batch_frames:
            batch = torch.cat(pending)
            pending, pending_frames = [], 0
            update(batch)
            seen += len(batch)
            print(f"[kmeans] {seen} / {max_frames} frames", flush=True)
            if seen >= max_frames:
                break
    if pending and seen < max_frames:
        update(torch.cat(pending))
    if centroids is None:
        raise ValueError("no audio for k-means")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    torch.save(
        {
            "teacher": teacher.name,
            "layer": teacher.layer,
            # Labels must be computed with the same input normalization.
            "normalize": teacher.normalize,
            "centroids": centroids.cpu(),
        },
        tmp,
    )
    tmp.replace(out_path)
    print(f"[kmeans] saved {num_clusters} centroids to {out_path}", flush=True)
    return centroids
