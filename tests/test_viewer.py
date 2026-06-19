import numpy as np
import pytest

from mac_3d_recon_poc.visualization.viewer import artifact_figure

o3d = pytest.importorskip("open3d")
pytest.importorskip("plotly")


def test_pointcloud_viewer_returns_plotly_figure(tmp_path) -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float))
    path = tmp_path / "pointcloud.ply"
    assert o3d.io.write_point_cloud(str(path), pcd)

    figure = artifact_figure(path)

    assert figure.data
    assert figure.data[0].type == "scatter3d"
