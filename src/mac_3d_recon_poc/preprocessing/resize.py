"""Keyframe resize stage."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, UnidentifiedImageError

from mac_3d_recon_poc.errors import IngestError
from mac_3d_recon_poc.pipeline.types import KeyframeRef
from mac_3d_recon_poc.utils.logging import JsonlLogger


def resize_keyframes(
    keyframes: Sequence[KeyframeRef],
    resolution: int,
    *,
    logger: JsonlLogger | None = None,
) -> None:
    if resolution <= 0:
        raise IngestError("resolution must be greater than zero")

    resized = 0
    for keyframe in keyframes:
        path = Path(keyframe.path)
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                longest = max(image.size)
                if longest <= resolution:
                    continue
                scale = resolution / longest
                new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
                image.resize(new_size, Image.Resampling.LANCZOS).save(path, "PNG")
                resized += 1
        except (OSError, UnidentifiedImageError) as exc:
            raise IngestError(f"failed to resize keyframe: {path}") from exc

    if logger:
        logger.info("resized keyframes", stage="resize_preprocess", count=resized, resolution=resolution)
