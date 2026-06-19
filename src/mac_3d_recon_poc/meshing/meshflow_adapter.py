"""MeshFlow meshing adapter stub."""

from __future__ import annotations

from pathlib import Path

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import ModelUnavailableError
from mac_3d_recon_poc.meshing.base import MeshingModel
from mac_3d_recon_poc.pipeline.types import MeshResult


class MeshFlowAdapter(MeshingModel):
    def run(self, pointcloud_path: Path, output_dir: Path, config: AppConfig) -> MeshResult:
        raise ModelUnavailableError(
            "Meta MeshFlow",
            "Run experiments/meshflow_feasibility.py in an isolated environment with the research extra.",
            "MeshFlow is a PyTorch/CUDA generative model; CUDA is unavailable on Mac, and CPU/MPS runtime is unproven.",
        )
