"""Standalone point cloud cleanup entrypoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mac_3d_recon_poc.errors import ReconstructionError
from mac_3d_recon_poc.pointcloud.build import point_cloud_metadata, write_point_cloud
from mac_3d_recon_poc.pointcloud.filter import filter_point_cloud, keep_largest_cluster
from mac_3d_recon_poc.pointcloud.simplify import simplify_point_cloud


def clean_point_cloud_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    remove_outliers: bool = True,
    keep_largest: bool = False,
    cluster_eps: float = 0.08,
    min_cluster_points: int = 20,
    voxel_size: float = 0.01,
    max_points: int = 200_000,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    import open3d as o3d

    source = Path(input_path)
    if not source.exists():
        raise ReconstructionError(f"point cloud does not exist: {source}")
    pcd = o3d.io.read_point_cloud(str(source))
    before = point_cloud_metadata(pcd)
    pcd = filter_point_cloud(pcd, remove_outliers=remove_outliers)
    if keep_largest:
        pcd = keep_largest_cluster(pcd, eps=cluster_eps, min_points=min_cluster_points)
    pcd = simplify_point_cloud(pcd, voxel_size=voxel_size, max_points=max_points)
    after = write_point_cloud(pcd, output_path)
    metadata = {
        "input": str(source),
        "output": str(output_path),
        "before": before,
        "after": after,
        "settings": {
            "remove_outliers": remove_outliers,
            "keep_largest": keep_largest,
            "cluster_eps": cluster_eps,
            "min_cluster_points": min_cluster_points,
            "voxel_size": voxel_size,
            "max_points": max_points,
        },
    }
    if metadata_path is not None:
        destination = Path(metadata_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata
