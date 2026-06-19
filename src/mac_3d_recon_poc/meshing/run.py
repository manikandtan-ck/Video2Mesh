"""Standalone meshing helpers for existing point clouds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import MeshingError, ModelUnavailableError
from mac_3d_recon_poc.meshing.ball_pivoting import BallPivotingMeshingModel
from mac_3d_recon_poc.meshing.base import get_meshing_model
from mac_3d_recon_poc.pipeline.types import to_jsonable


def mesh_point_cloud_file(
    pointcloud_path: str | Path,
    output_dir: str | Path,
    *,
    mode: str = "poisson",
    depth: int = 8,
    export_formats: Sequence[str] = ("obj", "glb"),
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    source = Path(pointcloud_path)
    if not source.exists():
        raise MeshingError(f"point cloud does not exist: {source}")

    cfg = AppConfig.model_validate(
        {
            "meshing": {
                "enabled": True,
                "mode": mode,
                "depth": depth,
                "export_formats": list(export_formats),
            }
        }
    )
    warnings: list[str] = []
    try:
        result = get_meshing_model(mode).run(source, Path(output_dir), cfg)
    except ModelUnavailableError as exc:
        if mode == "meshflow":
            warnings.append(f"{exc}; falling back to Open3D poisson meshing")
            try:
                result = get_meshing_model("poisson").run(source, Path(output_dir), cfg)
            except MeshingError:
                result = BallPivotingMeshingModel().run(source, Path(output_dir), cfg)
        else:
            raise
    except MeshingError:
        if mode == "poisson":
            warnings.append("Poisson meshing failed; falling back to ball pivoting")
            result = BallPivotingMeshingModel().run(source, Path(output_dir), cfg)
        else:
            raise

    metadata = {
        "input": str(source),
        "requested_mode": mode,
        "method": result.method,
        "exports": {key: str(path) for key, path in result.exports.items()},
        "num_vertices": result.num_vertices,
        "num_faces": result.num_faces,
        "watertight": result.watertight,
        "warnings": warnings,
    }
    if metadata_path is not None:
        destination = Path(metadata_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(to_jsonable(metadata), indent=2, sort_keys=True), encoding="utf-8")
    return metadata
