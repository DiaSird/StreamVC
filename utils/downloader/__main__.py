"""Command-line dataset downloader.

    python -m utils.downloader --list
    python -m utils.downloader libritts_r --dest F:/datasets            # default subsets
    python -m utils.downloader libritts_r --dest F:/datasets --files train_clean_100.tar.gz,dev_clean.tar.gz
    python -m utils.downloader libritts_r --dest F:/datasets --all --mirror "EU (openslr.elda.org)"

The first mirror (Hugging Face) is used by default: it is far faster than
OpenSLR. Its parquet shards are converted to the same wav + txt layout.

Run the same command again to resume after an interruption (Ctrl+C keeps the
partial file). Finished files are verified (size + MD5) and skipped.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from utils.downloader.catalog import DATASETS
from utils.downloader.fetch import (
    Cancelled,
    DownloadError,
    archive_dir,
    download_file,
    extract_archive,
    pipeline,
    local_state,
)
from utils.downloader import hf
from utils.downloader.manager import disk_free, hf_subset, pick_mirror

GB = 1e9


def progress_bar(label: str) -> Callable[[str, int, int], None]:
    """Return an on_progress callback that redraws one console line."""
    last = [0.0, 0, time.time()]  # last redraw time, bytes at speed sample, sample time

    def draw(phase: str, done: int, total: int) -> None:
        now = time.time()
        if now - last[0] < 0.2 and done < total:
            return
        speed = (
            (done - last[1]) / max(now - last[2], 1e-6) if phase == "downloading" else 0
        )
        if now - last[2] > 2:
            last[1], last[2] = done, now
        last[0] = now
        width = 30
        filled = int(width * done / max(total, 1))
        extra = f" {speed / 1e6:6.1f} MB/s" if speed > 0 else ""
        sys.stdout.write(
            f"\r{label[:24]:24} {phase:11} [{'#' * filled}{'.' * (width - filled)}] "
            f"{done / GB:6.2f}/{total / GB:.2f} GB{extra}   "
        )
        sys.stdout.flush()

    return draw


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("dataset", nargs="?", choices=sorted(DATASETS))
    p.add_argument("--dest", type=Path, help="Folder to download and unpack into")
    p.add_argument(
        "--files", help="Comma-separated archive names (default: the recommended ones)"
    )
    p.add_argument("--all", action="store_true", help="Every archive of the dataset")
    p.add_argument("--mirror", help="Mirror name, see --list")
    p.add_argument("--no-extract", action="store_true", help="Download and verify only")
    p.add_argument(
        "--delete-archives",
        action="store_true",
        help="Remove each archive after unpacking",
    )
    p.add_argument("--list", action="store_true", help="Show datasets, files and sizes")
    args = p.parse_args()

    if args.list or not args.dataset:
        for ds in DATASETS.values():
            print(f"{ds.key}: {ds.title} ({ds.license}) {ds.homepage}")
            print(f"  mirrors: {', '.join(ds.mirrors)}")
            for f in ds.files:
                mark = "*" if f.default else " "
                print(f"  {mark} {f.name:28} {f.size / GB:7.2f} GB  {f.description}")
        print("(* = downloaded by default)")
        return
    if args.dest is None:
        p.error("--dest is required")

    ds = DATASETS[args.dataset]
    if args.all:
        entries = list(ds.files)
    elif args.files:
        entries = [ds.file(n.strip()) for n in args.files.split(",") if n.strip()]
    else:
        entries = [f for f in ds.files if f.default]
    dest = args.dest.resolve()
    if args.mirror and args.mirror not in ds.mirrors:
        p.error(f"unknown mirror {args.mirror!r}; choose from: {', '.join(ds.mirrors)}")
    mirror = pick_mirror(ds, args.mirror)
    base_url = ds.mirrors[mirror]
    if hf.is_hf(base_url) and (skip := [f.name for f in entries if f.hf_dir is None]):
        print(f"Not on {mirror}, skipped: {', '.join(skip)}")
        entries = [f for f in entries if f.hf_dir is not None]
    try:
        subsets = [hf_subset(ds, mirror, f) for f in entries]
    except DownloadError as exc:
        p.error(str(exc))
    sizes = [
        f.size if sub is None else sum(s.size for s in sub)
        for f, sub in zip(entries, subsets)
    ]
    states = [
        (
            local_state(dest, f.name, f.size)
            if sub is None
            else hf.local_state(dest, f.name, sub)
        )
        for f, sub in zip(entries, subsets)
    ]

    free = disk_free(dest)
    need = sum(size - st["bytes"] for size, st in zip(sizes, states))
    print(f"{ds.title} [{mirror}] -> {dest}")
    print(
        f"{len(entries)} archives, {sum(sizes) / GB:.2f} GB, "
        f"{need / GB:.2f} GB still to download"
        + (f", {free / GB:.1f} GB free" if free is not None else "")
    )
    if not args.no_extract:
        print("Unpacking needs about the same space again.")

    cancel = threading.Event()
    archives = []
    try:
        for f, sub, st in zip(entries, subsets, states):
            if st["state"] == "extracted":
                print(f"{f.name}: already unpacked, skipped")
                continue
            if sub is not None:
                paths = hf.download_subset(
                    hf.repo_of(base_url), sub, dest, progress_bar(f.name), cancel
                )
                print()
                if not args.no_extract and f.hf_dir is not None:
                    hf.convert_subset(
                        f.name,
                        f.hf_dir,
                        paths,
                        dest,
                        progress_bar(f.name),
                        cancel,
                        not args.delete_archives,
                    )
                    print()
                print(f"{f.name}: done")
                continue
            archives.append(f)

        # Archives: the next one downloads while the previous one unpacks.
        def fetch(i: int) -> None:
            f = archives[i]
            digest, algo = f.checksum()
            download_file(
                f.url(base_url),
                archive_dir(dest) / f.name,
                f.size,
                digest,
                progress_bar(f.name),
                cancel,
                algo,
            )
            print(f"\n{f.name}: downloaded")

        def unpack(i: int) -> None:
            f = archives[i]
            path = archive_dir(dest) / f.name
            if not args.no_extract and f.extract:
                extract_archive(path, dest / f.extract_to, lambda *a: None, cancel)
                if args.delete_archives:
                    path.unlink(missing_ok=True)
            print(f"\n{f.name}: done")

        pipeline(len(archives), fetch, unpack, cancel)
    except KeyboardInterrupt:
        cancel.set()
        print("\nInterrupted. Run the same command again to resume.")
        sys.exit(130)
    except (Cancelled, DownloadError) as exc:
        print(f"\nError: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
