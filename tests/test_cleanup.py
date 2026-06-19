import numpy as np
import pytest

from mac_3d_recon_poc.pointcloud.cleanup import clean_point_cloud_file
from mac_3d_recon_poc.pointcloud.filter import keep_largest_cluster

o3d = pytest.importorskip("open3d")


def test_keep_largest_cluster_removes_small_disconnected_cluster() -> None:
    large = np.array([[x * 0.01, 0.0, 0.0] for x in range(20)], dtype=float)
    small = np.array([[10.0 + x * 0.01, 0.0, 0.0] for x in range(4)], dtype=float)
    points = np.vstack([large, small])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    cleaned = keep_largest_cluster(pcd, eps=0.03, min_points=3)

    assert len(cleaned.points) == len(large)


def test_clean_point_cloud_file_writes_metadata(tmp_path) -> None:
    large = np.array([[x * 0.01, 0.0, 0.0] for x in range(20)], dtype=float)
    small = np.array([[10.0 + x * 0.01, 0.0, 0.0] for x in range(4)], dtype=float)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.vstack([large, small]))
    source = tmp_path / "source.ply"
    output = tmp_path / "cleaned.ply"
    metadata = tmp_path / "cleaned.json"
    assert o3d.io.write_point_cloud(str(source), pcd)

    result = clean_point_cloud_file(
        source,
        output,
        remove_outliers=False,
        keep_largest=True,
        cluster_eps=0.03,
        min_cluster_points=3,
        voxel_size=0.001,
        max_points=100,
        metadata_path=metadata,
    )

    assert output.exists()
    assert metadata.exists()
    assert result["before"]["num_points"] == 24
    assert result["after"]["num_points"] == 20
