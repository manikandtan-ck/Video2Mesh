"""Open3D ball-pivoting meshing fallback."""

from __future__ import annotations

from pathlib import Path

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import MeshingError
from mac_3d_recon_poc.io.exports import export_mesh
from mac_3d_recon_poc.meshing.base import MeshingModel, clean_mesh
from mac_3d_recon_poc.pipeline.types import MeshResult


class BallPivotingMeshingModel(MeshingModel):
    def run(self, pointcloud_path: Path, output_dir: Path, config: AppConfig) -> MeshResult:
        import numpy as np
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(str(pointcloud_path))
        if len(pcd.points) == 0:
            raise MeshingError(f"point cloud has no points: {pointcloud_path}")
        pcd.estimate_normals()
        distances = pcd.compute_nearest_neighbor_distance()
        avg_dist = float(np.mean(distances)) if distances else 0.02
        if avg_dist <= 0:
            avg_dist = 0.02
        radii = o3d.utility.DoubleVector([avg_dist * 1.5, avg_dist * 3.0])
        try:
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii)
        except Exception as exc:
            raise MeshingError(f"ball pivoting meshing failed: {exc}") from exc
        mesh = clean_mesh(mesh)
        if len(mesh.triangles) == 0:
            raise MeshingError("ball pivoting produced zero faces")
        exports = export_mesh(mesh, output_dir, config.meshing.export_formats)
        mesh_path = exports.get("obj") or next(iter(exports.values()), None)
        return MeshResult(
            method="ball_pivoting",
            mesh_path=mesh_path,
            exports=exports,
            num_vertices=len(mesh.vertices),
            num_faces=len(mesh.triangles),
            watertight=bool(mesh.is_watertight()),
        )
