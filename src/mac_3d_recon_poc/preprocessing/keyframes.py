"""Keyframe selection and manifest writing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np

from mac_3d_recon_poc.errors import IngestError
from mac_3d_recon_poc.pipeline.types import FrameRef, KeyframeRef
from mac_3d_recon_poc.utils.logging import JsonlLogger
from mac_3d_recon_poc.utils.paths import ensure_dir


def select_keyframes(
    frames: Sequence[FrameRef],
    count: int,
    out_dir: str | Path,
    *,
    sampling: str,
    logger: JsonlLogger | None = None,
) -> list[KeyframeRef]:
    if not frames:
        raise IngestError("cannot select keyframes from zero frames")
    if count <= 0:
        raise IngestError("keyframe count must be greater than zero")

    selected_count = min(count, len(frames))
    if selected_count < count and logger:
        logger.warning(
            "requested more keyframes than available frames; clamping",
            stage="keyframe_selection",
            requested=count,
            available=len(frames),
        )
    if sampling != "uniform" and logger:
        logger.warning(
            "sampling mode not implemented in phase 2; using uniform",
            stage="keyframe_selection",
            requested=sampling,
        )

    indices = _uniform_indices(len(frames), selected_count)
    keyframe_dir = ensure_dir(out_dir)
    keyframes: list[KeyframeRef] = []
    for key_index, frame_index in enumerate(indices):
        frame = frames[frame_index]
        out_path = keyframe_dir / f"frame_{key_index:04d}.png"
        shutil.copy2(frame.path, out_path)
        keyframes.append(
            KeyframeRef(
                index=key_index,
                source_frame=frame.source_frame,
                timestamp_s=frame.timestamp_s,
                path=out_path,
                score=frame.score,
            )
        )

    if logger:
        logger.info("selected keyframes", stage="keyframe_selection", count=len(keyframes))
    return keyframes


def write_keyframe_manifest(
    keyframes: Sequence[KeyframeRef],
    run_id: str,
    source: str | Path,
    path: str | Path,
) -> Path:
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "source": str(source),
        "frames": [
            {
                "index": keyframe.index,
                "source_frame": keyframe.source_frame,
                "timestamp_s": keyframe.timestamp_s,
                "path": str(keyframe.path),
                "score": keyframe.score,
            }
            for keyframe in keyframes
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path


def _uniform_indices(total: int, count: int) -> list[int]:
    if count == 1:
        return [0]
    raw = np.linspace(0, total - 1, num=count)
    indices = [int(round(value)) for value in raw]
    deduped: list[int] = []
    for index in indices:
        if index not in deduped:
            deduped.append(index)
    cursor = 0
    while len(deduped) < count and cursor < total:
        if cursor not in deduped:
            deduped.append(cursor)
        cursor += 1
    return sorted(deduped[:count])
