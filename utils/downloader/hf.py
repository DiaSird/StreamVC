"""Hugging Face mirror: a subset is several parquet shards that are downloaded
(resumable, SHA-256 verified) and then converted to the same folder layout as
the original archives:

    <dest>/LibriTTS_R/<subset>/<speaker>/<chapter>/<id>.wav
                                                  /<id>.normalized.txt
                                                  /<id>.original.txt

Cache layout (next to the archives of the other mirrors):

    <dest>/_archives/hf/<shard dir>/<shard>.parquet[.part|.ok]   as in fetch.py
    <dest>/_archives/hf/<shard dir>/<shard>.parquet.converted    marker per shard
    <dest>/_archives/<archive name>.extracted                    whole subset done

The final marker is the same one the archive mirrors write, so a subset that
was unpacked from either source counts as done for both.
"""

from __future__ import annotations

import functools
import json
import re
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from utils.downloader.fetch import (
    USER_AGENT,
    TIMEOUT_S,
    DownloadError,
    ProgressFn,
    _check_cancel,
    archive_dir,
    download_file,
)

PREFIX = "hf:"  # mirror URLs of the form "hf:<owner>/<repo>"
_SAFE = re.compile(r"^[A-Za-z0-9_-]+$")
_AUDIO_SUFFIX = {b"RIFF": ".wav", b"fLaC": ".flac", b"OggS": ".ogg"}


@dataclass(frozen=True)
class Shard:
    path: str  # path inside the repo, e.g. data/dev.clean/dev.clean-00000-of-00004.parquet
    size: int
    sha256: str | None


def is_hf(base_url: str) -> bool:
    return base_url.startswith(PREFIX)


def repo_of(base_url: str) -> str:
    return base_url.removeprefix(PREFIX).strip("/")


@functools.lru_cache(maxsize=8)
def _tree(repo: str) -> tuple[Shard, ...]:
    """Every file of the dataset repo (one API call, cached per process)."""
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        items = json.load(r)
    return tuple(
        Shard(it["path"], it["size"], (it.get("lfs") or {}).get("oid"))
        for it in items
        if it.get("type") == "file"
    )


def shards(repo: str, hf_dir: str) -> list[Shard]:
    """Parquet shards of one subset. Raises DownloadError if the repo is unreachable."""
    try:
        tree = _tree(repo)
    except OSError as exc:
        _tree.cache_clear()
        raise DownloadError(f"Hugging Face file list for {repo}: {exc}") from exc
    found = [
        s
        for s in tree
        if s.path.startswith(hf_dir.rstrip("/") + "/") and s.path.endswith(".parquet")
    ]
    if not found:
        raise DownloadError(f"no parquet files under {repo}/{hf_dir}")
    return sorted(found, key=lambda s: s.path)


def _cache_path(dest: Path, shard: Shard) -> Path:
    return archive_dir(dest) / "hf" / Path(*shard.path.split("/"))


def local_state(dest: Path, name: str, subset: list[Shard]) -> dict:
    """Like fetch.local_state, for a subset made of shards."""
    size = sum(s.size for s in subset)
    if (archive_dir(dest) / (name + ".extracted")).is_file():
        return {"state": "extracted", "bytes": size}
    have, complete = 0, 0
    for s in subset:
        p = _cache_path(dest, s)
        if p.is_file() and p.with_name(p.name + ".ok").is_file():
            have += s.size
            complete += 1
        elif (part := p.with_name(p.name + ".part")).is_file():
            have += min(part.stat().st_size, s.size)
        elif p.with_name(p.name + ".converted").is_file():  # archive already removed
            have += s.size
            complete += 1
    if complete == len(subset):
        return {"state": "downloaded", "bytes": size}
    return {"state": "partial" if have else "missing", "bytes": have}


def download_subset(
    repo: str,
    subset: list[Shard],
    dest: Path,
    on_progress: ProgressFn,
    cancel: threading.Event | None = None,
) -> list[Path]:
    """Download every shard; progress is reported for the whole subset."""
    total = sum(s.size for s in subset)
    before, paths = 0, []
    for s in subset:
        path = _cache_path(dest, s)
        paths.append(path)
        if path.with_name(path.name + ".converted").is_file() and not path.is_file():
            before += s.size  # converted earlier and the parquet was deleted
            continue

        def progress(phase: str, done: int, _total: int, before=before) -> None:
            on_progress(phase, before + done, total)

        download_file(
            f"https://huggingface.co/datasets/{repo}/resolve/main/{s.path}",
            path,
            s.size,
            s.sha256,
            progress,
            cancel,
            algo="sha256",
        )
        before += s.size
        on_progress("downloading", before, total)
    return paths


def convert_subset(
    name: str,
    hf_dir: str,
    paths: list[Path],
    dest: Path,
    on_progress: ProgressFn,
    cancel: threading.Event | None = None,
    keep_archives: bool = True,
) -> None:
    """Write the shards' audio and transcripts as files, then mark `name` extracted."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise DownloadError(
            "pyarrow is needed for the Hugging Face mirror: uv pip install pyarrow"
        ) from exc

    subset_dir = (
        hf_dir.rstrip("/").rsplit("/", 1)[-1].replace(".", "-")
    )  # dev.clean -> dev-clean
    if not _SAFE.match(subset_dir):
        raise DownloadError(f"unexpected subset name {subset_dir!r}")
    root = dest / "LibriTTS_R" / subset_dir
    sizes = [p.stat().st_size if p.is_file() else 0 for p in paths]
    total, before = sum(sizes) or 1, 0
    columns = [
        "audio",
        "text_normalized",
        "text_original",
        "speaker_id",
        "chapter_id",
        "id",
    ]
    for path, size in zip(paths, sizes):
        marker = path.with_name(path.name + ".converted")
        if not marker.is_file():
            pf = pq.ParquetFile(path)
            rows, n_rows = 0, max(pf.metadata.num_rows, 1)
            for batch in pf.iter_batches(batch_size=64, columns=columns):
                for row in batch.to_pylist():
                    _check_cancel(cancel)
                    spk, chap, uid = (
                        str(row[k]) for k in ("speaker_id", "chapter_id", "id")
                    )
                    if not all(_SAFE.match(x) for x in (spk, chap, uid)):
                        raise DownloadError(
                            f"unexpected ids in {path.name}: {spk}/{chap}/{uid}"
                        )
                    audio = row["audio"]["bytes"]
                    suffix = _AUDIO_SUFFIX.get(audio[:4])
                    if suffix is None:
                        raise DownloadError(
                            f"unknown audio format in {path.name} ({uid})"
                        )
                    folder = root / spk / chap
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / (uid + suffix)).write_bytes(audio)
                    (folder / f"{uid}.normalized.txt").write_text(
                        row["text_normalized"] or "", encoding="utf-8"
                    )
                    (folder / f"{uid}.original.txt").write_text(
                        row["text_original"] or "", encoding="utf-8"
                    )
                    rows += 1
                on_progress("extracting", before + size * rows // n_rows, total)
            del pf
            marker.write_text("ok")
        if not keep_archives:
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".ok").unlink(missing_ok=True)
        before += size
        on_progress("extracting", before, total)
    (archive_dir(dest) / (name + ".extracted")).write_text("ok")
