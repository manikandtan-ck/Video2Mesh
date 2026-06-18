"""Input detection and IO helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from mac_3d_recon_poc.errors import IngestError

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi"}


def detect_input_kind(path: str | Path) -> Literal["video", "images"]:
    source = Path(path)
    if not source.exists():
        raise IngestError(f"input path does not exist: {source}")
    if source.is_dir():
        return "images"
    if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
        return "video"
    raise IngestError(f"unsupported input path: {source}")
