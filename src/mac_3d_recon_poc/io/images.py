"""Image directory ingest."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from mac_3d_recon_poc.errors import IngestError
from mac_3d_recon_poc.pipeline.types import FrameRef
from mac_3d_recon_poc.utils.logging import JsonlLogger
from mac_3d_recon_poc.utils.paths import ensure_dir

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def ingest_images(
    image_dir: str | Path,
    out_dir: str | Path,
    *,
    logger: JsonlLogger | None = None,
) -> list[FrameRef]:
    source = Path(image_dir)
    if not source.is_dir():
        raise IngestError(f"image input is not a directory: {source}")

    images = sorted(
        path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise IngestError(f"image directory contains no supported images: {source}")

    frame_dir = ensure_dir(out_dir)
    frames: list[FrameRef] = []
    for index, image_path in enumerate(images):
        out_path = frame_dir / f"frame_{index:05d}.png"
        try:
            with Image.open(image_path) as image:
                image.convert("RGB").save(out_path, "PNG")
        except (OSError, UnidentifiedImageError) as exc:
            raise IngestError(f"failed to read image: {image_path}") from exc
        frames.append(
            FrameRef(
                index=index,
                source_frame=index,
                timestamp_s=0.0,
                path=out_path,
                score=1.0,
            )
        )

    if logger:
        logger.info("ingested images", stage="frame_ingest", count=len(frames), source=str(source))
    return frames
