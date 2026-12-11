"""Config file management and background training runs for the web UI.

Training is started as a separate process (`python train.py fit -c ...`) so a
crash or out-of-memory error cannot take the UI server down. Its console
output is collected line by line, and metrics are read from the
`metrics.csv` written by Lightning's CSVLogger.
"""

from __future__ import annotations

import csv
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from http import HTTPStatus
from pathlib import Path

from api_error import ApiError

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
RUNS_DIR = ROOT / "outputs" / "train_runs"
NAME_PATTERN = re.compile(r"^[\w.-]{1,64}$")
METRIC_KEYS = (
    "train/loss",
    "val/loss",
    "train/acc",
    "val/acc",
    "train/d_loss",
    "train/g_adv",
)
MAX_POINTS = 1000


def child_env() -> dict:
    """Unbuffered UTF-8 output so lines arrive immediately and decode cleanly."""
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    return env


# ------------------------------------------------------------------ configs
def config_path(name: str) -> Path:
    stem = name[:-5] if name.endswith(".yaml") else name
    if not NAME_PATTERN.match(stem):
        raise ApiError("bad_name", name)
    return CONFIG_DIR / f"{stem}.yaml"


def list_configs() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))


def read_config(name: str) -> str:
    path = config_path(name)
    if not path.is_file():
        raise ApiError("config_not_found", name, HTTPStatus.NOT_FOUND)
    return path.read_text(encoding="utf-8")


def save_config(name: str, text: str, overwrite: bool) -> str:
    path = config_path(name)
    if path.exists() and not overwrite:
        raise ApiError("config_exists", path.stem, HTTPStatus.CONFLICT)
    path.write_text(text, encoding="utf-8")
    return path.stem


def validate_config(text: str) -> dict:
    """Parse the YAML with the real LightningCLI (`--print_config`), no training.

    Returns {"ok": bool, "message": str}. The message is the resolved config
    on success, or the tail of the error output on failure.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        path.write_text(text, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "train.py", "fit", "-c", str(path), "--print_config"],
                cwd=ROOT,
                env=child_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "message": "timeout"}
    if proc.returncode == 0:
        return {"ok": True, "message": proc.stdout}
    lines = [l for l in proc.stderr.splitlines() if l.strip() and "Warning" not in l]
    return {"ok": False, "message": "\n".join(lines[-15:])}


# ----------------------------------------------------------------- training
STOP_FILE_NAME = "STOP_REQUESTED"
RESUME_NAMES = ("interrupted.ckpt", "last.ckpt")  # preferred resume targets


def find_resume_checkpoint(root_dir: Path) -> Path | None:
    """Newest checkpoint of a run directory, preferring interrupted/last.ckpt."""
    candidates = [p for p in root_dir.rglob("*.ckpt") if p.is_file()]
    if not candidates:
        return None
    preferred = [p for p in candidates if p.name in RESUME_NAMES]
    return max(preferred or candidates, key=lambda p: p.stat().st_mtime)


def checkpoint_step(path: Path) -> int | None:
    """Global step encoded in our checkpoint file names (e.g. step00001000.ckpt)."""
    match = re.search(r"(\d{6,})", path.stem)
    return int(match.group(1)) if match else None


def list_runs() -> list[dict]:
    """Past runs under outputs/train_runs, newest first."""
    if not RUNS_DIR.is_dir():
        return []
    runs = []
    for folder in sorted(RUNS_DIR.iterdir(), reverse=True):
        config = folder / "config.yaml"
        if not config.is_file():
            continue
        ckpt = find_resume_checkpoint(folder)
        steps = [
            s
            for s in (checkpoint_step(p) for p in folder.rglob("*.ckpt"))
            if s is not None
        ]
        runs.append(
            {
                "run_id": folder.name,
                "ckpt": str(ckpt.relative_to(ROOT)) if ckpt else None,
                "ckpt_mtime": ckpt.stat().st_mtime if ckpt else None,
                "max_step": max(steps) if steps else None,
            }
        )
    return runs


def run_dir(run_id: str) -> Path:
    if not NAME_PATTERN.match(run_id) or not (RUNS_DIR / run_id).is_dir():
        raise ApiError("run_not_found", run_id, HTTPStatus.NOT_FOUND)
    return RUNS_DIR / run_id


def read_run_config(run_id: str) -> str:
    return (run_dir(run_id) / "config.yaml").read_text(encoding="utf-8")


class TrainingRun:
    """One training subprocess plus its collected output."""

    def __init__(
        self,
        run_id: str,
        config_file: Path,
        root_dir: Path,
        name: str,
        resume_from: Path | None = None,
        cache_only: bool = False,
    ) -> None:
        self.run_id = run_id
        self.cache_only = cache_only
        self.name = name
        self.config_file = config_file
        self.root_dir = root_dir
        self.resume_from = resume_from
        self.stop_file = root_dir / STOP_FILE_NAME
        self.stop_file.unlink(missing_ok=True)
        self.lines: deque[str] = deque(maxlen=5000)
        self.total_lines = 0  # lines produced so far (also those dropped by the deque)
        self.started = time.time()
        self.finished: float | None = None
        self.returncode: int | None = None
        self.stop_mode: str | None = None  # None | "interrupt" | "kill"

        cmd = [
            sys.executable,
            "train.py",
            "cache" if cache_only else "fit",
            "-c",
            str(config_file),
            f"--trainer.default_root_dir={root_dir}",
            "--trainer.enable_progress_bar=false",
        ]
        if resume_from is not None:
            # Lightning restores weights, optimizer, scheduler and global step.
            cmd.append(f"--ckpt_path={resume_from}")
        env = child_env()
        env["STREAMVC_STOP_FILE"] = str(
            self.stop_file
        )  # read by utils.callbacks.GracefulStop
        self.proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            # Own process group so kill() can end DataLoader workers too.
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._wait, daemon=True).start()

    def _pump(self) -> None:
        """Collect the child's output lines."""
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.append(line.rstrip("\n"))
            self.total_lines += 1

    def _wait(self) -> None:
        """Track the exit code separately: worker processes may keep the
        output pipe open for a while after the trainer itself has exited."""
        self.returncode = self.proc.wait()
        self.finished = time.time()
        self.stop_file.unlink(missing_ok=True)

    @property
    def running(self) -> bool:
        return self.returncode is None

    def interrupt(self) -> None:
        """Same as Ctrl+C: save interrupted.ckpt, then exit cleanly."""
        if self.running:
            if self.cache_only:  # finished shards are kept: rerun to resume
                self.kill()
                self.stop_mode = "interrupt"
                return
            self.stop_mode = self.stop_mode or "interrupt"
            self.stop_file.write_text("stop", encoding="utf-8")

    def kill(self) -> None:
        """Force-kill the process tree immediately (progress since the last
        checkpoint is lost)."""
        if not self.running:
            return
        self.stop_mode = "kill"
        if os.name == "nt":
            # /T kills the whole tree (DataLoader workers), /F forces it.
            subprocess.run(
                ["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                capture_output=True,
            )
        else:
            os.killpg(self.proc.pid, signal.SIGKILL)

    def new_lines(self, since: int) -> tuple[list[str], int]:
        """Lines with index >= `since` that are still buffered."""
        first = self.total_lines - len(self.lines)
        start = max(since, first)
        return list(self.lines)[start - first :], self.total_lines

    def metrics(self) -> dict[str, list[list[float]]]:
        """Merge every metrics.csv of the run (one per resume): {key: [[step, value], ...]}."""
        series: dict[str, dict[float, float]] = {k: {} for k in METRIC_KEYS}
        for path in sorted(
            self.root_dir.rglob("metrics.csv"), key=lambda p: p.stat().st_mtime
        ):
            try:
                with path.open(newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        if not row.get("step"):
                            continue
                        for key in METRIC_KEYS:
                            if row.get(key):
                                # Later files (resumed runs) overwrite repeated steps.
                                series[key][float(row["step"])] = float(row[key])
            except (OSError, ValueError, csv.Error):
                continue
        out = {}
        for key, points in series.items():
            if points:
                pairs = sorted([s, v] for s, v in points.items())
                # Thin long series so the browser draws at most MAX_POINTS per line.
                out[key] = pairs[:: max(1, len(pairs) // MAX_POINTS)]
        return out

    def status(self, since: int) -> dict:
        lines, total = self.new_lines(since)
        end = self.finished or time.time()
        if self.running:
            state = "interrupting" if self.stop_mode == "interrupt" else "running"
        elif self.stop_mode == "interrupt":
            state = "interrupted"
        elif self.stop_mode == "kill":
            state = "stopped"
        else:
            state = "finished" if self.returncode == 0 else "failed"
        return {
            "run_id": self.run_id,
            "name": self.name,
            "cache_only": self.cache_only,
            "state": state,
            "returncode": self.returncode,
            "elapsed_s": round(end - self.started, 1),
            "lines": lines,
            "next": total,
            "metrics": self.metrics(),
            "root_dir": str(self.root_dir.relative_to(ROOT)),
            "resumed_from": (
                str(self.resume_from.relative_to(ROOT)) if self.resume_from else None
            ),
        }


class TrainingManager:
    """Allows one training run at a time."""

    def __init__(self) -> None:
        self.run: TrainingRun | None = None
        self.lock = threading.Lock()

    def start(
        self,
        text: str,
        name: str,
        resume_run_id: str | None = None,
        cache_only: bool = False,
    ) -> dict:
        """Start a new run, or resume `resume_run_id` from its newest checkpoint.

        cache_only: only build the token cache (`python train.py cache`).
        """
        with self.lock:
            if self.run and self.run.running:
                raise ApiError("train_running", status=HTTPStatus.CONFLICT)
            resume_from = None
            if resume_run_id and not cache_only:
                root_dir = run_dir(resume_run_id)
                resume_from = find_resume_checkpoint(root_dir)
                if resume_from is None:
                    raise ApiError("no_checkpoint", resume_run_id, HTTPStatus.CONFLICT)
                run_id = resume_run_id
                # Keep the previous config for reference before overwriting it.
                old = root_dir / "config.yaml"
                if old.is_file():
                    old.replace(
                        root_dir / f"config.{time.strftime('%Y%m%d-%H%M%S')}.yaml"
                    )
            else:
                run_id = time.strftime("%Y%m%d-%H%M%S") + (
                    "-cache" if cache_only else ""
                )
                root_dir = RUNS_DIR / run_id
                root_dir.mkdir(parents=True, exist_ok=True)
            # Keep the exact config used for this run next to its logs.
            config_file = root_dir / "config.yaml"
            config_file.write_text(text, encoding="utf-8")
            self.run = TrainingRun(
                run_id,
                config_file,
                root_dir,
                name or "untitled",
                resume_from,
                cache_only=cache_only,
            )
            return self.run.status(0)

    def _require_running(self) -> TrainingRun:
        if not self.run or not self.run.running:
            raise ApiError("train_not_running", status=HTTPStatus.CONFLICT)
        return self.run

    def interrupt(self) -> dict:
        self._require_running().interrupt()
        return {"ok": True}

    def kill(self) -> dict:
        self._require_running().kill()
        return {"ok": True}

    def status(self, since: int) -> dict:
        if not self.run:
            return {"state": "idle", "lines": [], "next": 0, "metrics": {}}
        return self.run.status(since)

    @property
    def running(self) -> bool:
        return bool(self.run and self.run.running)
