"""Deterministic synthetic reconstruction model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import ReconstructionError
from mac_3d_recon_poc.pipeline.types import KeyframeRef, ReconstructionResult
from mac_3d_recon_poc.reconstruction.base import ReconstructionModel
from mac_3d_recon_poc.utils.paths import ensure_dir


class PlaceholderReconstructionModel(ReconstructionModel):
    def run(
        self,
        frames: Sequence[KeyframeRef],
        output_dir: Path,
        config: AppConfig,
    ) -> ReconstructionResult:
        if not frames:
            raise ReconstructionError("placeholder reconstruction requires at least one keyframe")

        recon_dir = ensure_dir(output_dir)
        depth_dir = ensure_dir(recon_dir / "depth")
        seed = int(config.reconstruction.seed) + len(frames)
        points = _generate_points(seed=seed, frame_count=len(frames))
        points_path = recon_dir / "points.npy"
        np.save(points_path, points)

        poses_path = recon_dir / "poses.json"
        poses = {
            "method": "placeholder",
            "frames": [
                {
                    "index": frame.index,
                    "source_frame": frame.source_frame,
                    "timestamp_s": frame.timestamp_s,
                    "path": str(frame.path),
                    "pose": _camera_pose(frame.index, len(frames)),
                }
                for frame in frames
            ],
        }
        poses_path.write_text(json.dumps(poses, indent=2), encoding="utf-8")

        return ReconstructionResult(
            method="placeholder",
            poses_path=poses_path,
            depth_dir=depth_dir,
            points_path=points_path,
            confidence=1.0,
        )


def _generate_points(seed: int, frame_count: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count = max(1200, frame_count * 220)
    phi = rng.uniform(0.0, 2.0 * np.pi, count)
    cos_theta = rng.uniform(-1.0, 1.0, count)
    theta = np.arccos(cos_theta)
    radius = 1.0 + rng.normal(0.0, 0.035, count)
    x = radius * np.sin(theta) * np.cos(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(theta)

    # Add a small deterministic base plane so meshing has non-spherical variation.
    plane_count = max(120, frame_count * 24)
    plane_xy = rng.uniform(-0.8, 0.8, size=(plane_count, 2))
    plane_z = np.full((plane_count, 1), -0.85)
    sphere = np.column_stack([x, y, z])
    plane = np.column_stack([plane_xy, plane_z])
    xyz = np.vstack([sphere, plane])

    colors = (xyz - xyz.min(axis=0)) / np.maximum(np.ptp(xyz, axis=0), 1e-9)
    return np.column_stack([xyz, colors]).astype(np.float64)


def _camera_pose(index: int, total: int) -> list[list[float]]:
    angle = 2.0 * np.pi * index / max(total, 1)
    x = float(np.cos(angle) * 2.5)
    y = float(np.sin(angle) * 2.5)
    return [
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, y],
        [0.0, 0.0, 1.0, 1.2],
        [0.0, 0.0, 0.0, 1.0],
    ]
