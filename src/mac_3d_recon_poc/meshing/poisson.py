"""Open3D Poisson meshing."""

from __future__ import annotations

from pathlib import Path

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import MeshingError
from mac_3d_recon_poc.io.exports import export_mesh
from mac_3d_recon_poc.meshing.base import MeshingModel, clean_mesh
from mac_3d_recon_poc.pipeline.types import MeshResult


class PoissonMeshingModel(MeshingModel):
    def run(self, pointcloud_path: Path, output_dir: Path, config: AppConfig) -> MeshResult:
        import numpy as np
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(str(pointcloud_path))
        if len(pcd.points) == 0:
            raise MeshingError(f"point cloud has no points: {pointcloud_path}")
        pcd.estimate_normals()
        pcd.orient_normals_consistent_tangent_plane(min(30, max(3, len(pcd.points) - 1)))
        try:
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd,
                depth=config.meshing.depth,
            )
        except Exception as exc:
            raise MeshingError(f"poisson meshing failed: {exc}") from exc
        if len(mesh.triangles) == 0:
            raise MeshingError("poisson meshing produced zero faces")

        bbox = pcd.get_axis_aligned_bounding_box()
        mesh = mesh.crop(bbox)
        if len(mesh.triangles) == 0:
            raise MeshingError("poisson mesh was empty after bbox crop")
        if len(densities) == len(mesh.vertices):
            density_values = np.asarray(densities)
            if len(density_values):
                keep_threshold = np.quantile(density_values, 0.02)
                mesh.remove_vertices_by_mask(density_values < keep_threshold)
        mesh = clean_mesh(mesh)
        exports = export_mesh(mesh, output_dir, config.meshing.export_formats)
        mesh_path = exports.get("obj") or next(iter(exports.values()), None)
        return MeshResult(
            method="poisson",
            mesh_path=mesh_path,
            exports=exports,
            num_vertices=len(mesh.vertices),
            num_faces=len(mesh.triangles),
            watertight=bool(mesh.is_watertight()),
        )
