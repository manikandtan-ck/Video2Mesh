"""DVLT/DejaView reconstruction adapter stub.

The default MVP must not import torch or NVIDIA research code. This adapter is
an explicit boundary that reports why the model is unavailable in the Mac-first
runtime until the isolated experiment proves otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import ModelUnavailableError
from mac_3d_recon_poc.pipeline.types import KeyframeRef, ReconstructionResult
from mac_3d_recon_poc.reconstruction.base import ReconstructionModel


class DVLTAdapter(ReconstructionModel):
    def run(
        self,
        frames: Sequence[KeyframeRef],
        output_dir: Path,
        config: AppConfig,
    ) -> ReconstructionResult:
        raise ModelUnavailableError(
            "NVIDIA DVLT/DejaView",
            "Run experiments/dvlt_feasibility.py in an isolated environment with the research extra.",
            "The referenced NVIDIA model path is CUDA-centric; CUDA is unavailable on Mac, and MPS support is unproven.",
        )
