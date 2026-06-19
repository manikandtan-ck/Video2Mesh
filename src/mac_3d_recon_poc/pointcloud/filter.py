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


def keep_largest_cluster(pcd, *, eps: float, min_points: int):
    import open3d as o3d

    points = np.asarray(pcd.points)
    if len(points) == 0:
        return pcd
    labels = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    valid_labels = labels[labels >= 0]
    if len(valid_labels) == 0:
        return pcd
    unique, counts = np.unique(valid_labels, return_counts=True)
    largest = int(unique[np.argmax(counts)])
    indices = np.flatnonzero(labels == largest).tolist()
    clustered = pcd.select_by_index(indices)
    if not isinstance(clustered, o3d.geometry.PointCloud):
        return pcd
    return clustered
