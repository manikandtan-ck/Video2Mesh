"""Video frame extraction."""

from __future__ import annotations

from pathlib import Path

from mac_3d_recon_poc.errors import IngestError
from mac_3d_recon_poc.pipeline.types import FrameRef
from mac_3d_recon_poc.utils.logging import JsonlLogger
from mac_3d_recon_poc.utils.paths import ensure_dir


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    logger: JsonlLogger | None = None,
) -> list[FrameRef]:
    import cv2

    source = Path(video_path)
    frame_dir = ensure_dir(out_dir)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise IngestError(f"failed to open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frames: list[FrameRef] = []
    source_frame = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            out_path = frame_dir / f"frame_{len(frames):05d}.png"
            if not cv2.imwrite(str(out_path), frame):
                raise IngestError(f"failed to write extracted frame: {out_path}")
            frames.append(
                FrameRef(
                    index=len(frames),
                    source_frame=source_frame,
                    timestamp_s=source_frame / fps,
                    path=out_path,
                    score=1.0,
                )
            )
            source_frame += 1
    finally:
        capture.release()

    if not frames:
        raise IngestError(f"video produced zero frames: {source}")
    if logger:
        logger.info("extracted video frames", stage="frame_ingest", count=len(frames), source=str(source))
    return frames
