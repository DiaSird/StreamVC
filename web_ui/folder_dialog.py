"""Native "choose folder" dialog for the web UI.

A browser cannot reveal the full path of a folder picked in its own dialog,
so the server (which runs on the user's machine) opens the operating
system's dialog with tkinter. It runs in a child process because tkinter
must own the main thread of its process.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

from api_error import ApiError

ROOT = Path(__file__).resolve().parents[1]

DIALOG_SCRIPT = r"""
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)  # show above the browser window
path = filedialog.askdirectory(initialdir=sys.argv[1] or None, title=sys.argv[2], parent=root)
sys.stdout.write(path or "")
"""

_lock = threading.Lock()  # one dialog at a time


def pick_folder(initial: str = "", title: str = "Select folder") -> str | None:
    """Open the dialog; return a path relative to the project if inside it,
    an absolute path otherwise, or None if cancelled."""
    start = Path(initial) if initial else ROOT
    if not start.is_absolute():
        start = ROOT / start
    while not start.is_dir() and start != start.parent:
        start = start.parent
    if not _lock.acquire(blocking=False):
        raise ApiError("dialog_open")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", DIALOG_SCRIPT, str(start), title],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=3600,
        )
    except subprocess.TimeoutExpired:
        return None
    finally:
        _lock.release()
    if proc.returncode != 0:
        raise ApiError("dialog_failed", proc.stderr.strip()[-300:])
    chosen = proc.stdout.strip()
    if not chosen:
        return None
    path = Path(chosen).resolve()
    try:
        return path.relative_to(ROOT.resolve()).as_posix() or "."
    except ValueError:
        return path.as_posix()
