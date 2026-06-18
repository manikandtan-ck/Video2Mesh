"""Meshing model interface and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import MeshingError, ModelUnavailableError
from mac_3d_recon_poc.pipeline.types import MeshResult


class MeshingModel(ABC):
    @abstractmethod
    def run(self, pointcloud_path: Path, output_dir: Path, config: AppConfig) -> MeshResult:
        """Run meshing for a point cloud."""


def get_meshing_model(mode: str) -> MeshingModel:
    if mode == "poisson":
        from mac_3d_recon_poc.meshing.poisson import PoissonMeshingModel

        return PoissonMeshingModel()
    if mode == "ball_pivoting":
        from mac_3d_recon_poc.meshing.ball_pivoting import BallPivotingMeshingModel

        return BallPivotingMeshingModel()
    if mode == "meshflow":
        raise ModelUnavailableError(
            "MeshFlow",
            "Install the research extra and run experiments/meshflow_feasibility.py in isolation.",
            "MeshFlow is a PyTorch/CUDA generative mesh model; CUDA is unavailable on Mac.",
        )
    raise MeshingError(f"unknown meshing mode: {mode}")


def clean_mesh(mesh):
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    try:
        mesh.remove_non_manifold_edges()
    except AttributeError:
        pass
    return mesh
