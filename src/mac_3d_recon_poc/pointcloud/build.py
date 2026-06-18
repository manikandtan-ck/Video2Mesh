"""Build PLY point cloud artifacts from reconstruction output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mac_3d_recon_poc.errors import ReconstructionError
from mac_3d_recon_poc.pipeline.types import ReconstructionResult
from mac_3d_recon_poc.utils.logging import JsonlLogger


def build_point_cloud(
    result: ReconstructionResult,
    out_path: str | Path,
    *,
    logger: JsonlLogger | None = None,
) -> dict[str, Any]:
    import open3d as o3d

    points = np.load(result.points_path)
    if points.ndim != 2 or points.shape[1] not in {3, 6}:
        raise ReconstructionError(f"expected points.npy shape (N,3) or (N,6), got {points.shape}")
    if len(points) == 0:
        if logger:
            logger.warning("empty reconstruction points; using fallback cloud", stage="pointcloud_build")
        points = _fallback_points()

    pcd = point_cloud_from_array(points)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(out), pcd, write_ascii=False):
        raise ReconstructionError(f"failed to write point cloud: {out}")
    metadata = point_cloud_metadata(pcd)
    if logger:
        logger.info("wrote point cloud", stage="pointcloud_build", path=str(out), **metadata)
    return metadata


def point_cloud_from_array(points: np.ndarray):
    import open3d as o3d

    finite = np.isfinite(points[:, :3]).all(axis=1)
    points = points[finite]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3].astype(np.float64))
    if points.shape[1] == 6:
        colors = np.clip(points[:, 3:6], 0.0, 1.0)
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    return pcd


def write_point_cloud(pcd, out_path: str | Path, *, logger: JsonlLogger | None = None) -> dict[str, Any]:
    import open3d as o3d

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(out), pcd, write_ascii=False):
        raise ReconstructionError(f"failed to write point cloud: {out}")
    metadata = point_cloud_metadata(pcd)
    if logger:
        logger.info("wrote point cloud", stage="pointcloud_filter_simplify", path=str(out), **metadata)
    return metadata


def point_cloud_metadata(pcd, voxel_size: float | None = None) -> dict[str, Any]:
    points = np.asarray(pcd.points)
    if len(points) == 0:
        bbox = {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}
    else:
        bbox = {
            "min": points.min(axis=0).astype(float).tolist(),
            "max": points.max(axis=0).astype(float).tolist(),
        }
    metadata: dict[str, Any] = {"num_points": int(len(points)), "bbox": bbox}
    if voxel_size is not None:
        metadata["voxel_size"] = voxel_size
    return metadata


def _fallback_points() -> np.ndarray:
    coords = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [-0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    colors = (coords + 0.5).clip(0.0, 1.0)
    return np.column_stack([coords, colors])
