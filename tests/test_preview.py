import numpy as np
import pytest

from mac_3d_recon_poc.visualization.preview import render_preview

o3d = pytest.importorskip("open3d")


def test_preview_writes_fallback_png_by_default(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float))
    source = tmp_path / "pointcloud.ply"
    assert o3d.io.write_point_cloud(str(source), pcd)

    preview = render_preview(source, tmp_path / "preview.png")

    assert preview is not None
    assert preview.exists()
