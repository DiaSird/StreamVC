"""Background download job for the web UI: one job at a time, polled for status."""

from __future__ import annotations

import shutil
import threading
import time
import traceback
from pathlib import Path

from utils.downloader import hf
from utils.downloader.catalog import DATASETS, Dataset, FileEntry
from utils.downloader.fetch import (
    Cancelled,
    DownloadError,
    archive_dir,
    download_file,
    extract_archive,
    pipeline,
    local_state,
)


def pick_mirror(ds: Dataset, mirror: str | None) -> str:
    return mirror if mirror in ds.mirrors else next(iter(ds.mirrors))


def hf_subset(ds: Dataset, mirror: str, entry: FileEntry) -> list[hf.Shard] | None:
    """Shards of `entry` when `mirror` is a Hugging Face repo, else None."""
    base = ds.mirrors[mirror]
    if not hf.is_hf(base):
        return None
    if entry.hf_dir is None:
        raise DownloadError(f"{entry.name} is not available from {mirror}")
    return hf.shards(hf.repo_of(base), entry.hf_dir)


def describe(dest: Path | None = None, mirror: str | None = None) -> list[dict]:
    """Catalog for the UI, with sizes for `mirror` and what exists under `dest`."""
    out = []
    for ds in DATASETS.values():
        chosen = pick_mirror(ds, mirror)
        is_hf = hf.is_hf(ds.mirrors[chosen])
        files = []
        for f in ds.files:
            entry = {
                "name": f.name,
                "size": f.size,
                "description": f.description,
                "default": f.default,
                "md5": bool(f.checksum()[0]),
                "available": True,
            }
            subset = None
            if is_hf:
                try:
                    subset = hf_subset(ds, chosen, f)
                    entry["size"] = sum(s.size for s in subset or [])
                except DownloadError as exc:
                    entry.update(available=False, unavailable=str(exc))
            if dest is not None:
                if subset is not None:
                    entry.update(hf.local_state(dest, f.name, subset))
                else:
                    entry.update(local_state(dest, f.name, f.size))
            files.append(entry)
        out.append(
            {
                "key": ds.key,
                "title": ds.title,
                "license": ds.license,
                "homepage": ds.homepage,
                "description": ds.description,
                "mirrors": list(ds.mirrors),
                "mirror": chosen,
                "notes": list(ds.notes),
                "files": files,
            }
        )
    return out


def disk_free(dest: Path) -> int | None:
    """Free bytes on the drive of `dest` (its nearest existing parent)."""
    probe = dest
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


class DownloadManager:
    """Runs one download job in a thread. `status()` is safe to call anytime."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.job: dict | None = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(
        self,
        dataset_key: str,
        names: list[str],
        dest: Path,
        mirror: str,
        extract: bool = True,
        keep_archives: bool = True,
    ) -> dict:
        if self.running:
            raise RuntimeError("busy")
        ds: Dataset = DATASETS[dataset_key]
        entries = [ds.file(n) for n in names]
        mirror = pick_mirror(ds, mirror)
        # Shard lists for the Hugging Face mirror (fetched before the thread so
        # an unreachable Hub or a missing subset is reported right away).
        subsets = [hf_subset(ds, mirror, e) for e in entries]
        sizes = [
            e.size if sub is None else sum(s.size for s in sub)
            for e, sub in zip(entries, subsets)
        ]
        self.cancel_event.clear()
        self.job = {
            "dataset": ds.key,
            "title": ds.title,
            "dest": str(dest),
            "mirror": mirror,
            "extract": extract,
            "keep_archives": keep_archives,
            "state": "running",
            "error": None,
            "started": time.time(),
            "finished": None,
            "files": [
                {
                    "name": e.name,
                    "size": size,
                    "state": "queued",
                    "phase": "",
                    "done": 0,
                    "total": size,
                    "error": None,
                }
                for e, size in zip(entries, sizes)
            ],
            "speed_bps": 0.0,
            "eta_s": None,
        }
        self.thread = threading.Thread(
            target=self._run,
            args=(
                ds,
                entries,
                subsets,
                sizes,
                dest,
                ds.mirrors[mirror],
                extract,
                keep_archives,
            ),
            daemon=True,
        )
        self.thread.start()
        return self.status()

    def cancel(self) -> dict:
        self.cancel_event.set()
        return self.status()

    def status(self) -> dict:
        with self.lock:
            if self.job is None:
                return {"state": "idle"}
            job = {**self.job, "files": [dict(f) for f in self._job()["files"]]}
        job["overall"] = {
            "done": sum(map(self._downloaded, job["files"])),
            "total": sum(f["size"] for f in job["files"]) or 1,
        }
        return job

    @staticmethod
    def _downloaded(f: dict) -> int:
        """Archive bytes on disk for one file (the overall bar counts downloads only)."""
        if (
            f["state"] == "done"
            or f["phase"] == "extracting"
            or f.get("have", 0) >= f["size"]
        ):
            return f["size"]
        if f["phase"] == "downloading":
            return f["done"]
        return f.get("have", 0)  # queued / checking: what was already there

    def _job(self) -> dict:
        """The current job (only called while one exists)."""
        if self.job is None:
            raise RuntimeError("no download job")
        return self.job

    # ------------------------------------------------------------ worker
    def _update(self, index: int, **fields) -> None:
        with self.lock:
            self._job()["files"][index].update(fields)

    def _run(
        self,
        ds,
        entries,
        subsets,
        sizes,
        dest: Path,
        base_url: str,
        extract: bool,
        keep_archives: bool,
    ) -> None:
        folder = archive_dir(dest)
        window: list[tuple[float, int]] = (
            []
        )  # (time, total downloaded) for the speed estimate
        total_bytes = sum(sizes)
        archives: list = (
            []
        )  # (index, entry, on_progress, bytes on disk) of plain archives
        try:
            for i, (entry, subset, size) in enumerate(zip(entries, subsets, sizes)):
                if subset is None:
                    state = local_state(dest, entry.name, entry.size)
                else:
                    state = hf.local_state(dest, entry.name, subset)
                self._update(i, have=state["bytes"])
                if state["state"] == "extracted" or (
                    state["state"] == "downloaded" and not extract
                ):
                    self._update(i, state="done", phase="", done=size, skipped=True)
                    continue
                before = sum(sizes[:i])

                def on_progress(
                    phase: str, done: int, total: int, i=i, before=before
                ) -> None:
                    self._update(
                        i, state="running", phase=phase, done=done, total=total
                    )
                    if phase == "downloading":
                        now = time.time()
                        window.append((now, before + done))
                        while window and now - window[0][0] > 10:
                            window.pop(0)
                        if len(window) > 1 and window[-1][0] > window[0][0]:
                            speed = (window[-1][1] - window[0][1]) / (
                                window[-1][0] - window[0][0]
                            )
                            with self.lock:
                                self._job()["speed_bps"] = speed
                                self._job()["eta_s"] = (
                                    (total_bytes - before - done) / speed
                                    if speed > 0
                                    else None
                                )

                if subset is not None:
                    self._update(
                        i, state="running", phase="downloading", done=state["bytes"]
                    )
                    paths = hf.download_subset(
                        hf.repo_of(base_url),
                        subset,
                        dest,
                        on_progress,
                        self.cancel_event,
                    )
                    self._update(i, have=size)
                    if extract:
                        hf.convert_subset(
                            entry.name,
                            entry.hf_dir,
                            paths,
                            dest,
                            on_progress,
                            self.cancel_event,
                            keep_archives,
                        )
                    self._update(i, state="done", phase="", done=size, total=size)
                    continue
                archives.append((i, entry, on_progress, state["bytes"]))

            # Archives: the next one downloads while the previous one unpacks.
            def fetch(k: int) -> None:
                i, entry, on_progress, have = archives[k]
                self._update(i, state="running", phase="downloading", done=have)
                digest, algo = entry.checksum()
                download_file(
                    entry.url(base_url),
                    folder / entry.name,
                    entry.size,
                    digest,
                    on_progress,
                    self.cancel_event,
                    algo,
                )
                self._update(i, have=entry.size)
                if not (extract and entry.extract):
                    self._update(
                        i, state="done", phase="", done=entry.size, total=entry.size
                    )
                else:
                    self._update(i, state="queued", phase="extracting", done=0)

            def unpack(k: int) -> None:
                i, entry, on_progress, _ = archives[k]
                if not (extract and entry.extract):
                    return
                extract_archive(
                    folder / entry.name,
                    dest / entry.extract_to,
                    on_progress,
                    self.cancel_event,
                )
                if not keep_archives:
                    (folder / entry.name).unlink(missing_ok=True)
                self._update(
                    i, state="done", phase="", done=entry.size, total=entry.size
                )

            pipeline(len(archives), fetch, unpack, self.cancel_event)
            final = "done"
        except Cancelled:
            final = "cancelled"
        except Exception as exc:  # report to the UI
            traceback.print_exc()
            final = "error"
            with self.lock:
                self._job()["error"] = f"{type(exc).__name__}: {exc}"
                for f in self._job()["files"]:
                    if f["state"] == "running":
                        f["state"], f["error"] = "error", self._job()["error"]
        with self.lock:
            for f in self._job()["files"]:
                if f["state"] in ("running", "queued") and final == "cancelled":
                    f["state"] = "cancelled"
            self._job().update(
                state=final, finished=time.time(), speed_bps=0.0, eta_s=None
            )
