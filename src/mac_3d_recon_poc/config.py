"""Configuration schema and loader for the reconstruction pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


DeviceMode = Literal["auto", "cpu", "mps"]
ReconstructionMode = Literal["placeholder", "colmap", "dvlt"]
MeshingMode = Literal["poisson", "ball_pivoting", "meshflow"]
SamplingMode = Literal["uniform", "sharpness", "scene_change"]


class InputCfg(BaseModel):
    path: Path | None = None


class OutputCfg(BaseModel):
    root: Path = Path("outputs")
    overwrite: bool = False
    explicit: bool = False


class PreprocessingCfg(BaseModel):
    keyframes: int = Field(default=16, ge=1, le=500)
    resolution: int = Field(default=512, gt=0)
    sampling: SamplingMode = "uniform"


class ReconstructionCfg(BaseModel):
    mode: ReconstructionMode = "placeholder"
    device: DeviceMode = "cpu"
    seed: int = 42


class PointCloudCfg(BaseModel):
    max_points: int = Field(default=200_000, gt=0)
    voxel_size: float = Field(default=0.01, gt=0)
    remove_outliers: bool = True
    keep_largest_cluster: bool = False
    cluster_eps: float = Field(default=0.08, gt=0)
    min_cluster_points: int = Field(default=20, gt=0)


class MeshingCfg(BaseModel):
    enabled: bool = True
    mode: MeshingMode = "poisson"
    depth: int = Field(default=8, ge=1)
    export_formats: list[Literal["obj", "glb"]] = Field(default_factory=lambda: ["obj", "glb"])

    @field_validator("export_formats")
    @classmethod
    def export_formats_must_not_be_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one export format is required")
        return value


class UiCfg(BaseModel):
    enabled: bool = False


class DebugCfg(BaseModel):
    verbose: bool = False
    keep_intermediate: bool = True


class AppConfig(BaseModel):
    """Top-level app configuration.

    CLI flags override file values, which override these defaults.
    """

    model_config = ConfigDict(extra="forbid")

    input: InputCfg = Field(default_factory=InputCfg)
    output: OutputCfg = Field(default_factory=OutputCfg)
    preprocessing: PreprocessingCfg = Field(default_factory=PreprocessingCfg)
    reconstruction: ReconstructionCfg = Field(default_factory=ReconstructionCfg)
    pointcloud: PointCloudCfg = Field(default_factory=PointCloudCfg)
    meshing: MeshingCfg = Field(default_factory=MeshingCfg)
    ui: UiCfg = Field(default_factory=UiCfg)
    debug: DebugCfg = Field(default_factory=DebugCfg)


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> AppConfig:
    """Load YAML config and apply dotted-key overrides."""

    data: dict[str, Any] = {}
    if path is not None:
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"config file must contain a mapping: {config_path}")
        data = loaded

    if overrides:
        data = _deep_merge(data, _expand_dotted_keys(overrides))

    try:
        return AppConfig.model_validate(data)
    except ValidationError:
        raise


def _deep_merge(base: Mapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _expand_dotted_keys(values: Mapping[str, Any]) -> dict[str, Any]:
    expanded: dict[str, Any] = {}
    for dotted_key, value in values.items():
        cursor = expanded
        parts = str(dotted_key).split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return expanded
