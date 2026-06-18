"""Point cloud filtering."""

from __future__ import annotations

import numpy as np


def filter_point_cloud(pcd, *, remove_outliers: bool = True):
    import open3d as o3d

    points = np.asarray(pcd.points)
    if len(points) == 0:
        return pcd
    mask = np.isfinite(points).all(axis=1)
    filtered = pcd.select_by_index(np.flatnonzero(mask).tolist())
    if remove_outliers and len(filtered.points) >= 20:
        filtered, _ = filtered.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if not isinstance(filtered, o3d.geometry.PointCloud):
        return pcd
    return filtered
