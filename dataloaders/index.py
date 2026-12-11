"""Cached audio file index for large corpora such as LibriTTS-R.

Opening every file to read its header (`sf.info`) costs minutes for the
~375k LibriTTS-R utterances on Windows. This module walks the tree once with
`os.scandir` (on Windows the size and mtime come for free with the directory
listing), and stores (relpath, size, mtime_ns, frames, sample_rate) in a
manifest at `<root>/.soundstorm_index.tsv`. On later runs only new or changed
files are opened, and the headers of a first build are read in parallel
threads (libsndfile releases the GIL while it reads).

The manifest is unfiltered: callers apply their own minimum duration, so the
train (min 1 s) and validation (min 0 s) datasets share the same cache file.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from utils.audio import AUDIO_EXTENSIONS, get_audio_info

# The file name is kept from the SoundStorm version of this project, so
# already indexed dataset folders are not scanned again.
MANIFEST_NAME = ".soundstorm_index.tsv"
_HEADER = "# soundstorm-index v1\trelpath\tsize\tmtime_ns\tframes\tsample_rate\n"


def _walk(root: Path) -> dict[str, tuple[int, int]]:
    """relpath (posix) -> (size, mtime_ns) for every audio file under root."""
    found: dict[str, tuple[int, int]] = {}
    prefix = len(str(root)) + 1
    stack = [str(root)]

    while stack:
        directory = stack.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir():
                stack.append(entry.path)
            elif os.path.splitext(entry.name)[1].lower() in AUDIO_EXTENSIONS:
                st = entry.stat()
                rel = entry.path[prefix:].replace(os.sep, "/")
                found[rel] = (st.st_size, st.st_mtime_ns)

    return found


def _load_manifest(path: Path) -> dict[str, tuple[int, int, int, int]]:
    """relpath -> (size, mtime_ns, frames, sample_rate). Empty if missing/stale."""
    try:
        with open(path, encoding="utf-8") as f:
            if f.readline() != _HEADER:
                return {}
            cached = {}
            for line in f:
                rel, size, mtime, frames, rate = line.rstrip("\n").split("\t")
                cached[rel] = (int(size), int(mtime), int(frames), int(rate))
            return cached
    except (OSError, ValueError):
        return {}


def _save_manifest(path: Path, rows: dict[str, tuple[int, int, int, int]]) -> None:
    """Atomic write (temp file + replace). A read-only root just skips caching."""
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(_HEADER)
            for rel, (size, mtime, frames, rate) in rows.items():
                f.write(f"{rel}\t{size}\t{mtime}\t{frames}\t{rate}\n")
        os.replace(tmp, path)
    except OSError as e:
        print(f"[data] could not write index cache {path}: {e}", flush=True)
        tmp.unlink(missing_ok=True)


def _probe(path: str) -> tuple[int, int]:
    """(frames, sample_rate), or (0, 0) for an unreadable file (then skipped)."""
    try:
        return get_audio_info(path)
    except Exception:  # noqa: BLE001 - a broken file must not stop indexing
        return 0, 0


def scan_audio(
    root: str | Path, use_cache: bool = True, num_threads: int = 16
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Index all audio files under `root`.

    Returns:
        paths: Absolute file paths, sorted for reproducibility.
        frames: int64 array, number of samples per file.
        rates: int32 array, sample rate per file.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        return [], np.zeros(0, np.int64), np.zeros(0, np.int32)
    manifest = root / MANIFEST_NAME
    found = _walk(root)
    cached = _load_manifest(manifest) if use_cache else {}

    rows: dict[str, tuple[int, int, int, int]] = {}
    todo: list[str] = []
    for rel, (size, mtime) in found.items():
        hit = cached.get(rel)
        if hit is not None and hit[0] == size and hit[1] == mtime:
            rows[rel] = hit
        else:
            todo.append(rel)

    if todo:
        if len(todo) > 1000:
            print(
                f"[data] reading headers of {len(todo)} files under {root}", flush=True
            )
        with ThreadPoolExecutor(num_threads) as pool:
            infos = pool.map(_probe, (str(root / rel) for rel in todo), chunksize=64)
            for rel, (frames, rate) in zip(todo, infos):
                size, mtime = found[rel]
                rows[rel] = (size, mtime, frames, rate)

    rows = dict(sorted(rows.items()))
    if use_cache and (todo or len(rows) != len(cached)):
        _save_manifest(manifest, rows)

    paths = [str(root / rel) for rel, r in rows.items() if r[3] > 0]
    frames = np.fromiter((r[2] for r in rows.values() if r[3] > 0), np.int64)
    rates = np.fromiter((r[3] for r in rows.values() if r[3] > 0), np.int32)

    return paths, frames, rates
