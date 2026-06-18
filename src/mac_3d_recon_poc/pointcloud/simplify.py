"""Point cloud simplification."""

from __future__ import annotations

import numpy as np


def simplify_point_cloud(pcd, *, voxel_size: float, max_points: int):
    import open3d as o3d

    simplified = pcd
    if voxel_size > 0:
        simplified = simplified.voxel_down_sample(voxel_size=voxel_size)
    count = len(simplified.points)
    if count > max_points:
        indices = np.linspace(0, count - 1, num=max_points, dtype=int)
        simplified = simplified.select_by_index(indices.tolist())
    if not isinstance(simplified, o3d.geometry.PointCloud):
        return pcd
    return simplified
