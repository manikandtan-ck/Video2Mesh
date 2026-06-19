import numpy as np
import pytest

from mac_3d_recon_poc.io.exports import export_mesh
from mac_3d_recon_poc.meshing.run import mesh_point_cloud_file

o3d = pytest.importorskip("open3d")


def test_ply_readable(tmp_path) -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float))
    path = tmp_path / "pointcloud.ply"
    assert o3d.io.write_point_cloud(str(path), pcd)

    loaded = o3d.io.read_point_cloud(str(path))

    assert len(loaded.points) == 3


def test_mesh_formats(tmp_path) -> None:
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=8)
    mesh.compute_vertex_normals()

    exports = export_mesh(mesh, tmp_path, ["obj", "glb"])

    assert exports["obj"].exists()
    assert exports["glb"].exists()
    assert len(o3d.io.read_triangle_mesh(str(exports["obj"])).triangles) > 0


def test_mesh_point_cloud_file_exports_mesh(tmp_path) -> None:
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=8)
    mesh.compute_vertex_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=200)
    source = tmp_path / "source.ply"
    out_dir = tmp_path / "mesh"
    metadata = out_dir / "mesh.json"
    assert o3d.io.write_point_cloud(str(source), pcd)

    result = mesh_point_cloud_file(source, out_dir, mode="poisson", depth=4, metadata_path=metadata)

    assert result["num_faces"] > 0
    assert (out_dir / "mesh.obj").exists()
    assert (out_dir / "mesh.glb").exists()
    assert metadata.exists()
