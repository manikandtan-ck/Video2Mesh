"""Reconstruction model interface and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import ModelUnavailableError, ReconstructionError
from mac_3d_recon_poc.pipeline.types import KeyframeRef, ReconstructionResult


class ReconstructionModel(ABC):
    @abstractmethod
    def run(
        self,
        frames: Sequence[KeyframeRef],
        output_dir: Path,
        config: AppConfig,
    ) -> ReconstructionResult:
        """Run reconstruction for selected keyframes."""


def get_reconstruction_model(mode: str) -> ReconstructionModel:
    if mode == "placeholder":
        from mac_3d_recon_poc.reconstruction.placeholder import PlaceholderReconstructionModel

        return PlaceholderReconstructionModel()
    if mode == "colmap":
        raise ModelUnavailableError(
            "COLMAP",
            "Install the external COLMAP binary and add a dedicated adapter in a later phase.",
            "COLMAP is not bundled and CPU-only reconstruction can be slow on Mac.",
        )
    if mode == "dvlt":
        raise ModelUnavailableError(
            "DVLT",
            "Install the research extra and run experiments/dvlt_feasibility.py in isolation.",
            "DVLT expects PyTorch 2.5.1 with CUDA 12.4; CUDA is unavailable on Mac.",
        )
    raise ReconstructionError(f"unknown reconstruction mode: {mode}")
