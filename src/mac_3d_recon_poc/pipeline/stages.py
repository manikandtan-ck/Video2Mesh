"""Ordered stage metadata for pipeline summaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    description: str


STAGE_SEQUENCE: tuple[Stage, ...] = (
    Stage("input_validation", "Validate input path and kind"),
    Stage("frame_ingest", "Extract or normalize source frames"),
    Stage("keyframe_selection", "Select and manifest keyframes"),
    Stage("resize_preprocess", "Resize selected keyframes"),
    Stage("reconstruction", "Run reconstruction model"),
    Stage("pointcloud_build", "Build point cloud artifact"),
    Stage("pointcloud_filter_simplify", "Filter and simplify point cloud"),
    Stage("meshing", "Generate mesh artifacts"),
    Stage("mesh_cleanup", "Clean generated mesh"),
    Stage("preview_export", "Render preview or degrade gracefully"),
    Stage("run_metadata_logging", "Persist run summary and logs"),
)
