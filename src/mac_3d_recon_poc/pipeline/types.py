"""Serializable datatypes passed between pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class FrameRef:
    index: int
    source_frame: int
    timestamp_s: float
    path: Path
    score: float = 1.0


@dataclass(slots=True)
class KeyframeRef:
    index: int
    source_frame: int
    timestamp_s: float
    path: Path
    score: float = 1.0


@dataclass(slots=True)
class ReconstructionResult:
    method: str
    poses_path: Path
    depth_dir: Path
    points_path: Path
    confidence: float


@dataclass(slots=True)
class MeshResult:
    method: str
    mesh_path: Path | None
    exports: dict[str, Path]
    num_vertices: int
    num_faces: int
    watertight: bool


@dataclass(slots=True)
class RunSummary:
    run_id: str
    run_dir: Path
    config: dict[str, Any]
    device: str
    stages: list[dict[str, Any]]
    artifacts: dict[str, str]
    point_count: int | None = None
    mesh_vertices: int | None = None
    mesh_faces: int | None = None
    peak_memory_mb: float | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value
