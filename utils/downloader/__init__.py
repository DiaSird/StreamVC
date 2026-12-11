"""Dataset downloader: resumable, checksum-verified downloads with extraction.

Command line: python -m utils.downloader --help
Web UI: the "Datasets" tab (web_ui/server.py uses DownloadManager).
"""

from utils.downloader.catalog import DATASETS, Dataset, FileEntry
from utils.downloader.fetch import (
    Cancelled,
    DownloadError,
    download_file,
    extract_archive,
)

__all__ = [
    "DATASETS",
    "Dataset",
    "FileEntry",
    "Cancelled",
    "DownloadError",
    "download_file",
    "extract_archive",
]
