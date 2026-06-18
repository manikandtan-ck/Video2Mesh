"""Mesh export helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from mac_3d_recon_poc.errors import MeshingError
from mac_3d_recon_poc.utils.paths import ensure_dir


def export_mesh(mesh, out_dir: str | Path, formats: Sequence[str]) -> dict[str, Path]:
    import open3d as o3d

    destination = ensure_dir(out_dir)
    exports: dict[str, Path] = {}
    for fmt in formats:
        normalized = fmt.lower()
        if normalized not in {"obj", "glb"}:
            raise MeshingError(f"unsupported mesh export format: {fmt}")
        path = destination / f"mesh.{normalized}"
        if not o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=False):
            raise MeshingError(f"failed to write mesh export: {path}")
        exports[normalized] = path
    return exports
