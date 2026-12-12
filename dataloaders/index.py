"""Cached audio file index for large corpora such as LibriTTS-R.

Finding ~375k LibriTTS-R files is slow even with a header cache: listing and
stat-ing every file costs ~0.3 ms per file on a cold disk (about 2 minutes),
and opening every file for its header (`sf.info`) costs far more. This index
avoids both on later runs:

* The manifest `<root>/.soundstorm_index.tsv` stores every audio file
  (relpath, size, mtime_ns, frames, sample_rate) **and the mtime of every
  directory**. A directory's mtime changes whenever a file or subdirectory
  is added, removed or renamed in it.
* On a later run only the directories (~2.5k for LibriTTS-R) are stat-ed,
  in parallel threads. Unchanged directories reuse their cached files
  without being listed; changed ones are listed again and only new or
  changed files are probed; new subdirectories are walked.
* The first build walks the tree with parallel `os.scandir` calls (on
  Windows the size and mtime come with the listing) and reads headers in
  parallel threads (libsndfile releases the GIL).
* Results are also memoized per process (still checked against the
  directory mtimes), so the k-means preparation, the training set and later
  `setup()` calls do not parse the manifest again.

Limitation: a file rewritten in place under the same name, in a directory
whose entries did not change, is not noticed. Set
`data.use_index_cache: false` (or delete the manifest) to rebuild.

The manifest is unfiltered: callers apply their own minimum duration, so the
train (min 1 s) and validation (min 0 s) datasets share the same cache file.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from utils.audio import AUDIO_EXTENSIONS, get_audio_info

# The file name is kept from the SoundStorm version of this project.
MANIFEST_NAME = ".soundstorm_index.tsv"
_HEADER_V1 = "# soundstorm-index v1\trelpath\tsize\tmtime_ns\tframes\tsample_rate\n"
_HEADER = "# streamvc-index v2\trelpath\tsize\tmtime_ns\tframes\tsample_rate\n"
_DIR = "D"  # directory rows: D <tab> reldir <tab> mtime_ns

FileRow = tuple[int, int, int, int]  # size, mtime_ns, frames, sample_rate
Listing = tuple[dict[str, tuple[int, int]], dict[str, int]]  # files, subdirs
Result = tuple[list[str], np.ndarray, np.ndarray]

# root -> (dir mtimes, root listing, result)
_MEMO: dict[str, tuple[dict[str, int], Listing, Result]] = {}
_MEMO_LOCK = threading.Lock()


def _rel(root_len: int, path: str) -> str:
    return path[root_len:].replace(os.sep, "/")


def _abs(base: str, rel: str) -> str:
    return os.path.join(base, rel) if rel else base


def _list_dir(directory: str, root_len: int) -> Listing:
    """One directory: audio files -> (size, mtime_ns), subdirs -> mtime_ns."""
    files: dict[str, tuple[int, int]] = {}
    subdirs: dict[str, int] = {}
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return files, subdirs
    for entry in entries:
        try:
            if entry.is_dir():
                subdirs[_rel(root_len, entry.path)] = entry.stat().st_mtime_ns
            elif os.path.splitext(entry.name)[1].lower() in AUDIO_EXTENSIONS:
                st = entry.stat()
                files[_rel(root_len, entry.path)] = (st.st_size, st.st_mtime_ns)
        except OSError:
            continue
    return files, subdirs


def _walk(root: Path, start: dict[str, int], pool: ThreadPoolExecutor) -> Listing:
    """Breadth-first parallel walk from the directories `start` (reldir -> mtime).

    Returns every audio file (relpath -> (size, mtime_ns)) and directory
    (reldir -> mtime_ns) below them, `start` included.
    """
    base = str(root)
    root_len = len(base) + 1
    files: dict[str, tuple[int, int]] = {}
    dirs = dict(start)
    level = list(start)
    while level:
        listings = pool.map(lambda d: _list_dir(_abs(base, d), root_len), level)
        nxt: list[str] = []
        for f, sub in listings:
            files.update(f)
            dirs.update(sub)
            nxt += sub
        level = nxt
    return files, dirs


def _load_manifest(path: Path) -> tuple[dict[str, FileRow], dict[str, int] | None]:
    """(files, dirs). dirs is None for a v1 manifest (no directory mtimes)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}, None
    header, _, body = text.partition("\n")
    header += "\n"
    if header not in (_HEADER, _HEADER_V1):
        return {}, None
    files: dict[str, FileRow] = {}
    dirs: dict[str, int] = {}
    try:
        for line in body.splitlines():
            parts = line.split("\t")
            if len(parts) == 5:
                files[parts[0]] = (
                    int(parts[1]),
                    int(parts[2]),
                    int(parts[3]),
                    int(parts[4]),
                )
            elif len(parts) == 3 and parts[0] == _DIR:
                dirs[parts[1]] = int(parts[2])
    except ValueError:
        return {}, None
    return files, (dirs if header == _HEADER else None)


def _save_manifest(path: Path, files: dict[str, FileRow], dirs: dict[str, int]) -> None:
    """Atomic write (temp file + replace). A read-only root just skips caching."""
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    lines = [_HEADER]
    lines += [f"{_DIR}\t{d}\t{m}\n" for d, m in sorted(dirs.items())]
    lines += [f"{rel}\t{a}\t{b}\t{c}\t{d}\n" for rel, (a, b, c, d) in files.items()]
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(lines))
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


def _parent(rel: str) -> str:
    i = rel.rfind("/")
    return rel[:i] if i >= 0 else ""


def _stat_mtime(path: str) -> int | None:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _root_listing(root: Path) -> Listing:
    """Audio files and subdirectory names of the root itself (mtimes ignored for dirs)."""
    files, subdirs = _list_dir(str(root), len(str(root)) + 1)
    return files, dict.fromkeys(subdirs, 0)


def _refresh(
    root: Path,
    files: dict[str, FileRow],
    dirs: dict[str, int],
    pool: ThreadPoolExecutor,
) -> Listing:
    """Current (files, dirs), reusing the cached files of unchanged directories."""
    base = str(root)
    names = list(dirs)
    mtimes = list(pool.map(lambda d: _stat_mtime(_abs(base, d)), names))
    by_dir: dict[str, list[str]] = {}
    for rel in files:
        by_dir.setdefault(_parent(rel), []).append(rel)

    found: dict[str, tuple[int, int]] = {}
    current: dict[str, int] = {}
    changed: dict[str, int] = {}
    for d, m in zip(names, mtimes):
        if m is None:  # removed
            continue
        # The root is always listed again (one scandir): writing the manifest
        # into it changes its mtime on every save.
        if m != dirs[d] or not d:
            changed[d] = m
            continue
        current[d] = m
        for rel in by_dir.get(d, ()):
            found[rel] = files[rel][:2]

    if changed:
        root_len = len(base) + 1
        listings = pool.map(lambda d: _list_dir(_abs(base, d), root_len), list(changed))
        new_dirs: dict[str, int] = {}
        for (d, m), (f, sub) in zip(changed.items(), listings):
            current[d] = m
            found.update(f)
            new_dirs.update({s: sm for s, sm in sub.items() if s not in dirs})
        if new_dirs:  # whole new subtrees
            f, sub = _walk(root, new_dirs, pool)
            found.update(f)
            current.update(sub)
    return found, current


def scan_audio(
    root: str | Path, use_cache: bool = True, num_threads: int = 32
) -> Result:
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
    key = str(root)
    with ThreadPoolExecutor(num_threads) as pool:
        if use_cache:
            with _MEMO_LOCK:
                memo = _MEMO.get(key)
            if memo is not None:
                base = str(root)
                names = [d for d in memo[0] if d]
                mtimes = pool.map(lambda d: _stat_mtime(_abs(base, d)), names)
                same = all(m == memo[0][d] for d, m in zip(names, mtimes))
                if same and _root_listing(root) == memo[1]:
                    return memo[2]

        cached, cached_dirs = _load_manifest(manifest) if use_cache else ({}, None)
        if cached_dirs:
            found, dirs = _refresh(root, cached, cached_dirs, pool)
        else:
            found, dirs = _walk(root, {"": _stat_mtime(str(root)) or 0}, pool)

        rows: dict[str, FileRow] = {}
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
                    f"[data] reading headers of {len(todo)} files under {root}",
                    flush=True,
                )
            infos = pool.map(_probe, (str(root / rel) for rel in todo), chunksize=64)
            for rel, (frames, rate) in zip(todo, infos):
                size, mtime = found[rel]
                rows[rel] = (size, mtime, frames, rate)

    rows = dict(sorted(rows.items()))
    # The root's own mtime is ignored: saving the manifest changes it.
    dirs_changed = (
        cached_dirs is None
        or any(cached_dirs.get(d) != m for d, m in dirs.items() if d)
        or len(dirs) != len(cached_dirs)
    )
    if use_cache and (todo or rows.keys() != cached.keys() or dirs_changed):
        _save_manifest(manifest, rows, dirs)

    valid = [(rel, r) for rel, r in rows.items() if r[3] > 0]
    prefix = str(root) + os.sep
    paths = [prefix + rel.replace("/", os.sep) for rel, _ in valid]
    frames = np.fromiter((r[2] for _, r in valid), np.int64, len(valid))
    rates = np.fromiter((r[3] for _, r in valid), np.int32, len(valid))
    result: Result = (paths, frames, rates)
    if use_cache:
        with _MEMO_LOCK:
            _MEMO[key] = (dirs, _root_listing(root), result)
    return result
