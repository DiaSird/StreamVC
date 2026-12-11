"""StreamVC web UI server (standard library http.server only).

Tabs: Convert (voice conversion), Train (edit configs, run train.py, watch
logs) and Datasets (downloads).

Usage:
    python web_ui/server.py                      # opens http://127.0.0.1:7860
    python web_ui/server.py --ckpt path/to/last.ckpt --port 8000 --no-browser

The browser decodes any audio format it supports, converts it to 16 kHz mono
WAV, and posts it here as base64 JSON. Results are written to
outputs/web_ui/<id>/ and served back as WAV files.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from utils.audio import save_audio, to_mono  # noqa: E402
from utils.inference import StreamVCEngine  # noqa: E402
from utils import live  # noqa: E402
from utils.downloader import manager as downloads  # noqa: E402  (also exposes DATASETS)

import config_assist  # noqa: E402
import memory_estimate  # noqa: E402
import trainer_process as training  # noqa: E402  (web_ui/ is on sys.path)
from folder_dialog import pick_folder  # noqa: E402
from api_error import ApiError  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUT_DIR = ROOT / "outputs" / "web_ui"
CKPT_SEARCH_DIRS = ("lightning_logs", "checkpoints", "outputs")
CKPT_SUFFIXES = (".ckpt", ".pt")
MAX_BODY_BYTES = 200 * 1024 * 1024  # 200 MB of JSON (base64 audio)
MAX_CHUNK_FRAMES = 50  # 1 s
HISTORY_TYPE = "streamvc"  # older result folders (other models) are not listed
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".txt": "text/plain; charset=utf-8",
    ".json": "application/json",
}

# Audio examples of the StreamVC paper's demo page (LibriTTS test-clean
# sources converted to VCTK speakers), downloaded on first use and cached
# locally. Only names matching GOOGLE_FILE are fetched.
GOOGLE_BASE = "https://google-research.github.io/seanet/stream_vc/"
GOOGLE_DIR = ROOT / "outputs" / "google_stream_vc"
GOOGLE_FILE = re.compile(r"^samples/(source|target|converted)/[A-Za-z0-9_]+\.wav$")


# --------------------------------------------------------------------- state
class AppState:
    """Holds the loaded engine. A lock serialises model work across requests."""

    def __init__(self) -> None:
        self.engine: StreamVCEngine | None = None
        self.lock = threading.Lock()

    def load(self, ckpt: str, device: str | None) -> dict:
        path = Path(ckpt)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise ApiError("ckpt_not_found", ckpt, HTTPStatus.NOT_FOUND)
        with self.lock:
            self.engine = None  # free the old model before loading a new one
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.engine = StreamVCEngine(str(path), device=device or None)
            return self.engine.describe()

    def unload(self) -> None:
        with self.lock:
            self.engine = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def status(self) -> dict:
        return {
            "loaded": self.engine is not None,
            "model": self.engine.describe() if self.engine else None,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }


STATE = AppState()
TRAINING = training.TrainingManager()
DOWNLOADS = downloads.DownloadManager()


def dataset_dest(raw: str, required: bool = True) -> Path | None:
    """Download folder from the UI; relative paths are relative to the project."""
    raw = (raw or "").strip()
    if not raw:
        if required:
            raise ApiError("no_dest")
        return None
    path = Path(raw)
    return (path if path.is_absolute() else ROOT / path).resolve()


def start_download(body: dict) -> dict:
    """Start a dataset download job (see utils/downloader)."""
    if DOWNLOADS.running:
        raise ApiError("download_running", status=HTTPStatus.CONFLICT)
    key = str(body.get("dataset", ""))
    if key not in downloads.DATASETS:
        raise ApiError("bad_params", f"dataset={key}")
    known = {f.name for f in downloads.DATASETS[key].files}
    names = [str(n) for n in body.get("files", []) if str(n) in known]
    if not names:
        raise ApiError("no_files")
    dest = dataset_dest(str(body.get("dest", "")))
    if dest is None:  # required=True raises instead
        raise ApiError("no_dest")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        return DOWNLOADS.start(
            key,
            names,
            dest,
            str(body.get("mirror", "")),
            extract=bool(body.get("extract", True)),
            keep_archives=bool(body.get("keep_archives", True)),
        )
    except downloads.DownloadError as exc:  # e.g. Hugging Face unreachable
        raise ApiError("download_failed", str(exc)) from exc


# ------------------------------------------------------------------- helpers
def find_checkpoints() -> list[dict]:
    """List checkpoints under the usual training output folders, newest first."""
    found = []
    for name in CKPT_SEARCH_DIRS:
        base = ROOT / name
        if base.is_dir():
            found.extend(
                p for p in base.rglob("*") if p.suffix in CKPT_SUFFIXES and p.is_file()
            )
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {
            "path": str(p.relative_to(ROOT)),
            "size_mb": round(p.stat().st_size / 2**20, 1),
            "mtime": p.stat().st_mtime,
        }
        for p in found
        if "kmeans" not in p.parts  # k-means centroid files are not models
    ]


def decode_audio_field(data: str | None) -> tuple[torch.Tensor, int] | None:
    """base64 (optionally a data: URL) WAV -> mono waveform and sample rate."""
    if not data:
        return None
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        array, sample_rate = sf.read(
            io.BytesIO(base64.b64decode(data)), dtype="float32", always_2d=True
        )
    except Exception as exc:  # soundfile raises several error types
        raise ApiError("bad_audio", str(exc)) from exc
    if array.shape[0] == 0:
        raise ApiError("empty_audio")
    return to_mono(torch.from_numpy(array.T.copy())), sample_rate


def parse_options(body: dict) -> tuple[str, int]:
    mode = str(body.get("mode", "streaming"))
    if mode not in ("streaming", "offline"):
        raise ApiError("bad_params", f"mode={mode}")
    try:
        chunk = max(1, min(MAX_CHUNK_FRAMES, int(body.get("chunk_frames", 1))))
    except (TypeError, ValueError) as exc:
        raise ApiError("bad_params", str(exc)) from exc
    return mode, chunk


def run_conversion(body: dict) -> dict:
    """Decode inputs, convert, save WAVs and metadata."""
    if STATE.engine is None:
        raise ApiError("no_model", status=HTTPStatus.CONFLICT)
    source = decode_audio_field(body.get("source"))
    if source is None:
        raise ApiError("no_input")
    reference = decode_audio_field(body.get("reference"))
    if reference is None:
        raise ApiError("no_reference")
    mode, chunk = parse_options(body)

    with STATE.lock:
        engine = STATE.engine
        source_wav = engine.prepare(*source)
        reference_wav = engine.prepare(*reference)
        if (
            source_wav.shape[-1] < engine.hop * 5
            or reference_wav.shape[-1] < engine.hop * 5
        ):
            raise ApiError("too_short")
        result = engine.convert(source_wav, reference_wav, mode, chunk)
        sr = engine.sample_rate

    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    folder = OUTPUT_DIR / run_id
    files = {
        "converted": result.converted,
        "source": source_wav.cpu(),
        "reference": reference_wav.cpu(),
    }
    for name, wav in files.items():
        save_audio(folder / f"{name}.wav", wav, sr)

    meta = {
        "type": HISTORY_TYPE,
        "id": run_id,
        "created": time.time(),
        "name": body.get("name") or "untitled",
        "ckpt": engine.ckpt_path,
        "mode": mode,
        "chunk_frames": chunk,
        "stats": result.stats,
        "files": {name: f"/outputs/{run_id}/{name}.wav" for name in files},
        # Google's StreamVC output for the same demo pair, for comparison.
        "google": google_refs(body.get("google")),
    }
    (folder / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def google_sample(relative: str) -> Path:
    """Local copy of a file of the paper's demo page, downloaded on first use."""
    if not GOOGLE_FILE.match(relative):
        raise ApiError("bad_path", relative, HTTPStatus.FORBIDDEN)
    path = GOOGLE_DIR / relative
    if not path.is_file():
        request = urllib.request.Request(
            GOOGLE_BASE + relative, headers={"User-Agent": "StreamVC-UI"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read()
        except OSError as exc:  # URLError, HTTPError, timeouts
            raise ApiError(
                "google_fetch", f"{relative}: {exc}", HTTPStatus.BAD_GATEWAY
            ) from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)  # never leave a half-written file in the cache
    return path


def google_refs(refs) -> dict:
    """Keep only well-formed {track: "/google/<file>"} entries from the client."""
    if not isinstance(refs, dict):
        return {}
    return {
        str(key): url
        for key, url in refs.items()
        if isinstance(url, str)
        and url.startswith("/google/")
        and GOOGLE_FILE.match(url[len("/google/") :])
    }


class LiveState:
    """The running microphone -> speaker session (one at a time)."""

    def __init__(self) -> None:
        self.session: live.LiveSession | None = None
        self.lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self.session is not None and self.session.running

    def start(self, body: dict) -> dict:
        if STATE.engine is None:
            raise ApiError("no_model", status=HTTPStatus.CONFLICT)
        reference = decode_audio_field(body.get("reference"))
        if reference is None:
            raise ApiError("no_reference")
        _, chunk = parse_options(body)

        def device(key: str) -> int | None:
            value = body.get(key)
            return None if value in (None, "") else int(value)

        with self.lock:
            self.stop_locked()
            engine = STATE.engine
            ref = engine.prepare(*reference)
            if ref.shape[-1] < engine.hop * 5:
                raise ApiError("too_short")
            try:
                self.session = live.LiveSession(
                    engine,
                    ref,
                    device("input"),
                    device("output"),
                    chunk,
                    passthrough=bool(body.get("passthrough")),
                )
            except Exception as exc:  # PortAudio errors (busy device, bad rate, ...)
                raise ApiError("live_failed", str(exc)) from exc
            return self.session.status()

    def stop_locked(self) -> None:
        if self.session is not None:
            self.session.stop()
            self.session = None

    def stop(self) -> dict:
        with self.lock:
            self.stop_locked()
        return {"running": False}

    def status(self) -> dict:
        session = self.session
        if session is None:
            return {"running": False}
        status = session.status()
        if not session.running:  # the worker failed: release the devices
            self.stop()
        return status


LIVE = LiveState()


def list_history(limit: int = 50) -> list[dict]:
    if not OUTPUT_DIR.is_dir():
        return []
    items = []
    for meta_path in OUTPUT_DIR.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("type") == HISTORY_TYPE:
            items.append(meta)
    items.sort(key=lambda m: m.get("created", 0), reverse=True)
    return items[:limit]


def safe_join(base: Path, relative: str) -> Path:
    """Join without allowing '..' to escape `base`."""
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ApiError("bad_path", status=HTTPStatus.FORBIDDEN)
    return path


# ------------------------------------------------------------------- handler
class Handler(BaseHTTPRequestHandler):
    server_version = "StreamVCUI/1.0"

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - quieter console
        if not self.path.startswith(("/static", "/outputs", "/google")):
            sys.stderr.write(f"[{self.log_date_time_string()}] {format % args}\n")

    # --- responses
    def send_json(self, payload, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path) -> None:
        if not path.is_file():
            raise ApiError("not_found", status=HTTPStatus.NOT_FOUND)
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type", CONTENT_TYPES.get(path.suffix, "application/octet-stream")
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY_BYTES:
            raise ApiError("too_large", status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            raise ApiError("bad_json") from exc

    def handle_errors(self, func) -> None:
        try:
            func()
        except ApiError as exc:
            self.send_json(exc.payload(), exc.status)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.send_json(ApiError("oom").payload(), HTTPStatus.INSUFFICIENT_STORAGE)
        except Exception as exc:  # report unexpected failures to the UI
            traceback.print_exc()
            self.send_json(
                {"error": f"{type(exc).__name__}: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    # --- routes
    def do_GET(self) -> None:
        def route():
            url = urlparse(self.path)
            path = unquote(url.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if path in ("/", "/index.html"):
                self.send_file(STATIC_DIR / "index.html")
            elif path.startswith("/static/"):
                self.send_file(safe_join(STATIC_DIR, path[len("/static/") :]))
            elif path.startswith("/outputs/"):
                self.send_file(safe_join(OUTPUT_DIR, path[len("/outputs/") :]))
            elif path.startswith("/google/"):
                self.send_file(google_sample(path[len("/google/") :]))
            elif path == "/api/live/devices":
                try:
                    self.send_json(live.list_devices())
                except Exception as exc:  # no PortAudio / no devices
                    raise ApiError("live_failed", str(exc)) from exc
            elif path == "/api/live/status":
                self.send_json(LIVE.status())
            elif path == "/api/status":
                self.send_json(STATE.status())
            elif path == "/api/checkpoints":
                self.send_json(find_checkpoints())
            elif path == "/api/history":
                self.send_json(list_history())
            elif path == "/api/configs":
                self.send_json(training.list_configs())
            elif path == "/api/config":
                self.send_json(
                    {
                        "name": query.get("name", ""),
                        "text": training.read_config(query.get("name", "")),
                    }
                )
            elif path == "/api/config/schema":
                self.send_json(config_assist.schema())
            elif path == "/api/config/class":
                self.send_json(config_assist.class_args(query.get("path", "")))
            elif path == "/api/train/runs":
                self.send_json(training.list_runs())
            elif path == "/api/train/run_config":
                run_id = query.get("run_id", "")
                self.send_json(
                    {"run_id": run_id, "text": training.read_run_config(run_id)}
                )
            elif path == "/api/train/status":
                self.send_json(TRAINING.status(int(query.get("since", 0) or 0)))
            elif path == "/api/datasets":
                dest = dataset_dest(query.get("dest", ""), required=False)
                self.send_json(
                    {
                        "datasets": downloads.describe(dest, query.get("mirror")),
                        "free": downloads.disk_free(dest) if dest else None,
                    }
                )
            elif path == "/api/datasets/status":
                self.send_json(DOWNLOADS.status())
            else:
                raise ApiError("not_found", status=HTTPStatus.NOT_FOUND)

        self.handle_errors(route)

    def do_POST(self) -> None:
        def route():
            path = urlparse(self.path).path
            body = self.read_json()
            if path == "/api/load":
                device = body.get("device")
                if TRAINING.running and device != "cpu":
                    raise ApiError("train_busy_gpu", status=HTTPStatus.CONFLICT)
                LIVE.stop()  # the session uses the old model
                self.send_json(STATE.load(str(body.get("ckpt", "")), device))
            elif path == "/api/convert":
                if TRAINING.running and STATE.engine and STATE.engine.device != "cpu":
                    raise ApiError("train_busy_gpu", status=HTTPStatus.CONFLICT)
                if LIVE.running:  # the model is in streaming mode
                    raise ApiError("live_running", status=HTTPStatus.CONFLICT)
                self.send_json(run_conversion(body))
            elif path == "/api/live/start":
                if TRAINING.running and STATE.engine and STATE.engine.device != "cpu":
                    raise ApiError("train_busy_gpu", status=HTTPStatus.CONFLICT)
                self.send_json(LIVE.start(body))
            elif path == "/api/live/stop":
                self.send_json(LIVE.stop())
            elif path == "/api/config/save":
                name = training.save_config(
                    str(body.get("name", "")),
                    str(body.get("text", "")),
                    bool(body.get("overwrite")),
                )
                self.send_json({"name": name})
            elif path == "/api/config/validate":
                self.send_json(training.validate_config(str(body.get("text", ""))))
            elif path == "/api/config/format":
                self.send_json(
                    {"text": config_assist.format_yaml(str(body.get("text", "")))}
                )
            elif path == "/api/config/estimate":
                self.send_json(memory_estimate.estimate(str(body.get("text", ""))))
            elif path == "/api/pick_folder":
                self.send_json(
                    {
                        "path": pick_folder(
                            str(body.get("initial", "")), str(body.get("title", ""))
                        )
                    }
                )
            elif path == "/api/train/start":
                LIVE.stop()
                if STATE.engine is not None and STATE.engine.device != "cpu":
                    STATE.unload()  # free GPU memory for training
                self.send_json(
                    TRAINING.start(
                        str(body.get("text", "")),
                        str(body.get("name", "")),
                        body.get("resume_run_id") or None,
                        cache_only=bool(body.get("cache_only")),
                    )
                )
            elif path == "/api/train/interrupt":
                self.send_json(TRAINING.interrupt())  # like Ctrl+C: save and exit
            elif path == "/api/train/kill":
                self.send_json(TRAINING.kill())  # immediate, unsaved progress is lost
            elif path == "/api/datasets/start":
                self.send_json(start_download(body))
            elif path == "/api/datasets/cancel":
                self.send_json(
                    DOWNLOADS.cancel()
                )  # partial files are kept for resuming
            else:
                raise ApiError("not_found", status=HTTPStatus.NOT_FOUND)

        self.handle_errors(route)


def main() -> None:
    parser = argparse.ArgumentParser(description="StreamVC web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--ckpt", default=None, help="Checkpoint to load at startup")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.ckpt:
        print(f"Loading {args.ckpt} ...", flush=True)
        STATE.load(args.ckpt, args.device)
    config_assist.prefetch_schema()  # editor completion data (runs train.py --help)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"StreamVC UI: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        LIVE.stop()
        server.server_close()


if __name__ == "__main__":
    main()
