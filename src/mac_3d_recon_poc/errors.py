"""Project-specific exceptions for expected runtime failures."""

from __future__ import annotations


class ReconPocError(Exception):
    """Base exception for expected project failures."""


class IngestError(ReconPocError):
    """Input detection, video extraction, or image ingest failed."""


class ReconstructionError(ReconPocError):
    """Reconstruction stage failed."""


class MeshingError(ReconPocError):
    """Meshing or mesh export failed."""


class PipelineError(ReconPocError):
    """Pipeline orchestration failed after writing logs and summary."""


class ModelUnavailableError(ReconPocError):
    """Requested model is unavailable on this machine."""

    def __init__(self, model: str, install_hint: str, mac_reason: str) -> None:
        self.model = model
        self.install_hint = install_hint
        self.mac_reason = mac_reason
        super().__init__(
            f"{model} is unavailable. Install hint: {install_hint}. Mac note: {mac_reason}"
        )
