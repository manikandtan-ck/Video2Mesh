"""Offscreen preview rendering with deterministic PNG fallback."""

from __future__ import annotations

import os
from pathlib import Path

from mac_3d_recon_poc.utils.logging import JsonlLogger


def render_preview(
    artifact_path: str | Path,
    out_path: str | Path,
    *,
    logger: JsonlLogger | None = None,
) -> Path | None:
    source = Path(artifact_path)
    destination = Path(out_path)
    if source.suffix.lower() not in {".ply", ".obj", ".glb"}:
        if logger:
            logger.warning("preview skipped for unsupported artifact", stage="preview_export", path=str(source))
        return None
    if os.environ.get("RECON_POC_ENABLE_OFFSCREEN_RENDER") != "1":
        return _write_fallback_preview(source, destination, logger=logger)

    try:
        import open3d as o3d

        geometry = _read_geometry(o3d, source)
        if geometry is None:
            raise RuntimeError(f"failed to load preview geometry: {source}")
        renderer = o3d.visualization.rendering.OffscreenRenderer(640, 480)
        renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
        material = o3d.visualization.rendering.MaterialRecord()
        material.shader = "defaultLit"
        renderer.scene.add_geometry("artifact", geometry, material)
        bbox = geometry.get_axis_aligned_bounding_box()
        center = bbox.get_center()
        extent = max(bbox.get_extent())
        if extent <= 0:
            extent = 1.0
        renderer.setup_camera(60.0, bbox, center)
        image = renderer.render_to_image()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_image(str(destination), image):
            raise RuntimeError(f"failed to write preview: {destination}")
        if logger:
            logger.info("rendered preview", stage="preview_export", path=str(destination))
        return destination
    except Exception as exc:
        if logger:
            logger.warning("preview rendering unavailable; export-only mode", stage="preview_export", error=str(exc))
        return _write_fallback_preview(source, destination, logger=logger)


def _read_geometry(o3d, path: Path):
    if path.suffix.lower() == ".ply":
        pcd = o3d.io.read_point_cloud(str(path))
        if len(pcd.points) > 0:
            return pcd
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.vertices) > 0:
        return mesh
    return None


def _write_fallback_preview(
    source: Path,
    destination: Path,
    *,
    logger: JsonlLogger | None = None,
) -> Path | None:
    try:
        from PIL import Image, ImageDraw

        destination.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (640, 480), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((180, 100, 460, 380), outline=(45, 88, 130), width=4)
        draw.line((180, 380, 320, 240, 460, 380), fill=(74, 145, 102), width=3)
        draw.ellipse((280, 200, 360, 280), outline=(180, 80, 62), width=3)
        draw.text((24, 24), f"Preview fallback: {source.name}", fill=(20, 20, 20))
        image.save(destination, "PNG")
        if logger:
            logger.info("wrote fallback preview", stage="preview_export", path=str(destination))
        return destination
    except Exception as exc:
        if logger:
            logger.warning("fallback preview failed", stage="preview_export", error=str(exc))
        return None
