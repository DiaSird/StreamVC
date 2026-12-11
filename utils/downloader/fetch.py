"""Resumable, verified downloads and archive extraction (standard library only).

Layout under the destination folder:

    <dest>/_archives/<name>.part       bytes received so far (resumed on the next run)
    <dest>/_archives/<name>            complete archive, size and MD5 verified
    <dest>/_archives/<name>.ok         marker: the archive above passed verification
    <dest>/_archives/<name>.extracted  marker: the archive was fully unpacked into <dest>
    <dest>/_archives/<name>.corrupt    a file that failed verification (kept for inspection)

Corruption safety:
    - A download continues from the end of `.part` with an HTTP Range request.
      If the server ignores the range (answers 200), the file restarts from 0.
    - The MD5 of the whole file is updated while bytes are written; on resume
      the existing `.part` is hashed first. A size or checksum mismatch never
      becomes the final file: it is renamed to `.corrupt` and an error is raised.
    - The final name appears only after verification (atomic rename), and the
      `.extracted` marker only after every member was unpacked, so an
      interruption at any point is detected and redone on the next run.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import queue
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import IO, cast
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urljoin, urlsplit

CHUNK = 1 << 20  # 1 MiB per read
USER_AGENT = "StreamVC-downloader"
TIMEOUT_S = 60
MAX_RETRIES = 8  # network errors in a row before giving up
# Parallel download: the file is fetched as consecutive ranges of RANGE_SIZE
# on CONNECTIONS connections and appended to `.part` strictly in order, so
# `.part` always holds a contiguous prefix (resume and the running hash work
# as for one connection, and NTFS never has to zero-fill a gap).
# Each worker keeps one keep-alive connection to the final (post-redirect)
# URL: a fresh request costs 0.3-0.8 s on the Hugging Face CDN, which with
# 16 MB ranges ate half the throughput.
CONNECTIONS = 4  # one connection to Hugging Face: ~26 MB/s, four: ~68 MB/s
RANGE_SIZE = 32 << 20
AHEAD = 2  # extra ranges in flight beyond one per connection

# on_progress(phase, done_bytes, total_bytes). Phases: "checking" (hashing
# an existing file), "downloading", "extracting".
ProgressFn = Callable[[str, int, int], None]


class Cancelled(Exception):
    """Raised when the cancel event is set. Partial files are kept for resuming."""


class DownloadError(Exception):
    """Size or checksum mismatch, or the server failed repeatedly."""


def archive_dir(dest: Path) -> Path:
    return dest / "_archives"


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _hash_file(
    path: Path,
    hasher,
    on_progress: ProgressFn,
    total: int,
    cancel: threading.Event | None,
) -> int:
    """Feed an existing file into `hasher`. Returns the number of bytes read."""
    done = 0
    with path.open("rb") as f:
        while chunk := f.read(CHUNK * 8):
            _check_cancel(cancel)
            hasher.update(chunk)
            done += len(chunk)
            on_progress("checking", done, total)
    return done


def _set_aside(path: Path) -> Path:
    """Rename a bad file to <name>.corrupt (replacing an older one)."""
    bad = path.with_name(path.name.removesuffix(".part") + ".corrupt")
    path.replace(bad)
    return bad


def _open(url: str, offset: int):
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S
    )


class _NoRangeSupport(Exception):
    """The server answered a Range request with the whole file."""


def _resolve(url: str) -> str:
    """Follow redirects once (Hugging Face sends files to a signed CDN URL)."""
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        if response.status != 206:
            raise _NoRangeSupport()
        return response.geturl()


class _RangeClient:
    """One keep-alive HTTP(S) connection per worker thread."""

    def __init__(self) -> None:
        self.local = threading.local()

    def get(self, url: str, start: int, end: int):
        """Open GET url with Range [start, end); follows up to 5 redirects."""
        for _ in range(5):
            parts = urlsplit(url)
            key = (parts.scheme, parts.netloc)
            conn = getattr(self.local, "conn", None)
            if conn is None or getattr(self.local, "key", None) != key:
                if conn is not None:
                    conn.close()
                cls = (
                    http.client.HTTPSConnection
                    if parts.scheme == "https"
                    else http.client.HTTPConnection
                )
                conn = cls(parts.netloc, timeout=TIMEOUT_S)
                self.local.conn, self.local.key = conn, key
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            try:
                conn.request(
                    "GET",
                    path,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Range": f"bytes={start}-{end - 1}",
                    },
                )
                response = conn.getresponse()
            except (OSError, http.client.HTTPException):
                self.close()  # stale keep-alive connection: let the caller retry
                raise
            if response.status in (301, 302, 303, 307, 308):
                response.read()
                url = urljoin(url, response.getheader("Location", ""))
                continue
            return response
        raise DownloadError(f"too many redirects for {url}")

    def close(self) -> None:
        conn = getattr(self.local, "conn", None)
        if conn is not None:
            conn.close()
            self.local.conn = None


def _fetch_range(
    client: _RangeClient,
    original: str,
    url: str,
    start: int,
    end: int,
    stop: threading.Event,
    inflight: list[int],
) -> bytes:
    """Bytes [start, end) of `url`, retrying dropped connections."""
    buf = bytearray()
    retries = 0
    while start + len(buf) < end:
        if stop.is_set():
            raise Cancelled()
        offset = start + len(buf)
        try:
            response = client.get(url, offset, end)
            if response.status == 200:
                response.close()
                raise _NoRangeSupport()
            if response.status in (401, 403) and url != original:
                # The signed CDN URL expired: resolve the original again.
                response.read()
                retries += 1
                if retries > MAX_RETRIES:
                    raise DownloadError(f"HTTP {response.status} for {original}")
                url = _resolve(original)
                continue
            if response.status != 206:
                body = response.read(200)
                raise DownloadError(f"HTTP {response.status} for {url}: {body[:80]!r}")
            got = (response.getheader("Content-Range") or "").split(" ")[-1]
            if got.split("-")[0] != str(offset):
                raise DownloadError(f"unexpected Content-Range {got!r} for {url}")
            while chunk := response.read(CHUNK):
                if stop.is_set():
                    client.close()
                    raise Cancelled()
                buf += chunk
                inflight[0] += len(chunk)  # display only, races are harmless
                retries = 0
        except (OSError, http.client.HTTPException) as exc:  # dropped: retry
            client.close()
            retries += 1
            if retries > MAX_RETRIES:
                raise DownloadError(f"{url}: {exc}") from exc
            time.sleep(min(30, 2**retries))
    if len(buf) != end - start:
        raise DownloadError(f"{url}: range {start}-{end} returned {len(buf)} bytes")
    return bytes(buf)


def _download_parallel(
    url: str,
    part: Path,
    offset: int,
    size: int,
    hasher,
    on_progress: ProgressFn,
    cancel: threading.Event | None,
    connections: int,
) -> int:
    """Append [offset, size) to `part` using parallel range requests.

    Returns the new offset. Ranges finish out of order; at most
    connections + 2 of them are held in memory while waiting for the next
    one in sequence.
    """
    stop = threading.Event()
    inflight = [0]
    original = url
    try:
        url = _resolve(url)
    except (OSError, urllib.error.URLError):
        pass  # the workers retry with the original URL
    client = _RangeClient()
    ranges = iter(range(offset, size, RANGE_SIZE))
    pending: dict[int, Future] = {}
    synced = offset
    pool = ThreadPoolExecutor(connections, thread_name_prefix="download")

    def submit() -> None:
        start = next(ranges, None)
        if start is not None:
            end = min(start + RANGE_SIZE, size)
            pending[start] = pool.submit(
                _fetch_range, client, original, url, start, end, stop, inflight
            )

    try:
        for _ in range(connections + AHEAD):
            submit()
        with part.open("ab") as f:
            while offset < size:
                future = pending[offset]
                while not future.done():
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    wait([future], timeout=0.25, return_when=FIRST_COMPLETED)
                    on_progress("downloading", min(offset + inflight[0], size), size)
                data = future.result()  # re-raises a worker's error
                del pending[offset]
                f.write(data)
                hasher.update(data)
                offset += len(data)
                inflight[0] -= len(data)
                submit()
                on_progress(
                    "downloading", min(offset + max(inflight[0], 0), size), size
                )
                if offset - synced >= 256 << 20:  # keep the resumable prefix durable
                    f.flush()
                    os.fsync(f.fileno())
                    synced = offset
            f.flush()
            os.fsync(f.fileno())
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
    return offset


def download_file(
    url: str,
    path: Path,
    size: int,
    md5: str | None,
    on_progress: ProgressFn,
    cancel: threading.Event | None = None,
    algo: str = "md5",
    connections: int = CONNECTIONS,
) -> bool:
    """Download `url` to `path`, resuming `<path>.part`. Returns False if it was
    already complete and verified (nothing downloaded).

    `md5` is the expected hex digest of hash `algo` ("md5" or e.g. "sha256").
    Files larger than two ranges use `connections` parallel connections."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    ok_marker = path.with_name(path.name + ".ok")
    expected = md5 or f"size:{size}"
    new_hasher = lambda: hashlib.new(algo)  # noqa: E731

    # Already downloaded: trust the marker, otherwise verify once.
    if path.is_file():
        if (
            ok_marker.is_file()
            and ok_marker.read_text().strip() == expected
            and path.stat().st_size == size
        ):
            return False
        hasher = new_hasher()
        good = path.stat().st_size == size and (
            _hash_file(path, hasher, on_progress, size, cancel) == size
            and (md5 is None or hasher.hexdigest() == md5)
        )
        if good:
            ok_marker.write_text(expected)
            return False
        _set_aside(path)

    hasher = new_hasher()
    offset = part.stat().st_size if part.is_file() else 0
    if offset > size:  # cannot be ours: start over
        _set_aside(part)
        offset = 0
    if offset:
        _hash_file(part, hasher, on_progress, size, cancel)

    if connections > 1 and size - offset > 2 * RANGE_SIZE:
        try:
            offset = _download_parallel(
                url, part, offset, size, hasher, on_progress, cancel, connections
            )
        except _NoRangeSupport:
            # Only whole downloads are possible: fall back to one connection,
            # which restarts from zero if the server keeps ignoring ranges.
            offset = part.stat().st_size

    retries = 0
    while offset < size:
        _check_cancel(cancel)
        try:
            response = _open(url, offset)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset == size:
                break
            raise DownloadError(f"HTTP {exc.code} for {url}") from exc
        except OSError as exc:  # DNS, refused, timeout
            retries += 1
            if retries > MAX_RETRIES:
                raise DownloadError(f"{url}: {exc}") from exc
            time.sleep(min(30, 2**retries))
            continue

        with response:
            if offset and response.status == 200:
                # The server ignored the Range header: restart from zero.
                offset, hasher = 0, new_hasher()
                part.unlink(missing_ok=True)
            elif response.status == 206:
                content_range = response.headers.get(
                    "Content-Range", ""
                )  # bytes a-b/total
                start = content_range.split(" ")[-1].split("-")[0]
                if not start.isdigit() or int(start) != offset:
                    raise DownloadError(
                        f"unexpected Content-Range {content_range!r} for {url}"
                    )
            with part.open("ab") as f:
                try:
                    while chunk := response.read(CHUNK):
                        _check_cancel(cancel)
                        f.write(chunk)
                        hasher.update(chunk)
                        offset += len(chunk)
                        retries = 0
                        on_progress("downloading", offset, size)
                        if offset > size:
                            break
                except (
                    OSError,
                    urllib.error.URLError,
                ) as exc:  # connection dropped: resume
                    retries += 1
                    if retries > MAX_RETRIES:
                        raise DownloadError(f"{url}: {exc}") from exc
                    time.sleep(min(30, 2**retries))
                finally:
                    f.flush()
                    os.fsync(f.fileno())
        if offset > size:
            break

    if offset != size:
        bad = _set_aside(part)
        raise DownloadError(
            f"{path.name}: got {offset} bytes, expected {size} (kept as {bad.name})"
        )
    if md5 is not None and hasher.hexdigest() != md5:
        bad = _set_aside(part)
        raise DownloadError(
            f"{path.name}: {algo.upper()} mismatch (kept as {bad.name})"
        )
    part.replace(path)
    ok_marker.write_text(expected)
    return True


class _CountingReader:
    """File wrapper that reports how many compressed bytes were read."""

    def __init__(self, f, on_read: Callable[[int], None]) -> None:
        self.f, self.on_read, self.done = f, on_read, 0

    def read(self, n: int = -1) -> bytes:
        data = self.f.read(n)
        self.done += len(data)
        self.on_read(self.done)
        return data


# File writers. Creating a file costs ~0.4 ms on Windows (6261 files: parse
# 0.35 s, writes 2.3-2.6 s with 1 or 8 threads), so more threads do not help;
# one writer just overlaps the writes with reading the archive.
EXTRACT_THREADS = 2


def extract_archive(
    path: Path,
    dest: Path,
    on_progress: ProgressFn,
    cancel: threading.Event | None = None,
    threads: int = EXTRACT_THREADS,
) -> None:
    """Unpack a .tar / .tar.gz into `dest`, then write the `.extracted` marker.

    The archive is read once as a stream; regular files are handed to a pool
    of writer threads (file creation releases the GIL, and on Windows each new
    file costs far more than its bytes). Interrupted extractions are simply
    redone (members are overwritten).
    """
    if not path.name.endswith((".tar", ".tar.gz", ".tgz")):
        raise DownloadError(f"unsupported archive type: {path.name}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    total = path.stat().st_size
    made_dirs: set[Path] = set()
    jobs: queue.Queue = queue.Queue(maxsize=threads * 16)  # bounds memory
    errors: list[BaseException] = []

    def writer() -> None:
        while (job := jobs.get()) is not None:
            target, data = job
            try:
                with open(target, "wb") as f:
                    f.write(data)
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

    workers = [threading.Thread(target=writer, daemon=True) for _ in range(threads)]
    for w in workers:
        w.start()
    try:
        with path.open("rb") as raw:
            reader = _CountingReader(
                raw, lambda done: on_progress("extracting", done, total)
            )
            # "r|*" streams the archive once (no seeking), which suits large files.
            with tarfile.open(fileobj=cast(IO[bytes], reader), mode="r|*") as tar:
                for member in tar:
                    _check_cancel(cancel)
                    if errors:
                        raise errors[0]
                    # The "data" filter rejects absolute paths, ".." and
                    # special files, exactly as tar.extract(filter="data").
                    member = tarfile.data_filter(member, str(dest))
                    if not member.isfile():
                        tar.extract(member, dest, filter="data")
                        continue
                    target = dest / member.name
                    parent = target.parent
                    if parent not in made_dirs:
                        parent.mkdir(parents=True, exist_ok=True)
                        made_dirs.add(parent)
                    extracted = tar.extractfile(member)
                    if extracted is None:  # not a regular file after all
                        continue
                    data = extracted.read()
                    jobs.put((target, data))
    finally:
        for _ in workers:
            jobs.put(None)
        for w in workers:
            w.join()
    if errors:
        raise errors[0]
    path.with_name(path.name + ".extracted").write_text("ok")


def pipeline(
    count: int,
    download: Callable[[int], None],
    extract: Callable[[int], None],
    cancel: threading.Event,
) -> None:
    """download(0..count-1) in order on a background thread while extract(i)
    runs on the calling thread as soon as item i is downloaded.

    Unpacking thousands of small files is often slower than the download, so
    overlapping the two takes about max(download, extract) instead of the sum.
    The first error (or Cancelled) of either side is raised here; on an error
    `cancel` is set so that the download thread stops too.
    """
    ready: queue.Queue = queue.Queue()
    stop = threading.Event()

    def run() -> None:
        try:
            for i in range(count):
                if stop.is_set():
                    return
                download(i)
                ready.put((i, None))
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            ready.put((None, exc))

    thread = threading.Thread(target=run, name="pipeline-download", daemon=True)
    thread.start()
    try:
        for _ in range(count):
            while True:
                _check_cancel(cancel)
                try:
                    i, exc = ready.get(timeout=0.25)
                    break
                except queue.Empty:
                    continue
            if exc is not None:
                raise exc
            extract(i)
    except BaseException:
        # Stop a download in progress (download_file watches `cancel`).
        if cancel is not None:
            cancel.set()
        raise
    finally:
        stop.set()
        thread.join()


def local_state(dest: Path, name: str, size: int) -> dict:
    """What is already on disk for one archive (for display before downloading)."""
    folder = archive_dir(dest)
    final, part = folder / name, folder / (name + ".part")
    if (folder / (name + ".extracted")).is_file():
        return {"state": "extracted", "bytes": size}
    if final.is_file() and (folder / (name + ".ok")).is_file():
        return {"state": "downloaded", "bytes": size}
    if part.is_file():
        return {"state": "partial", "bytes": min(part.stat().st_size, size)}
    return {"state": "missing", "bytes": 0}
