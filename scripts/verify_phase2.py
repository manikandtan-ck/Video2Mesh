"""Verify that a run directory satisfies the Phase 2 artifact contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path


REQUIRED_ARTIFACTS = [
    "config",
    "keyframes",
    "mesh_glb",
    "mesh_obj",
    "pointcloud",
    "poses",
    "preview",
    "reconstruction_points",
]

EXPECTED_STAGES = [
    "input_validation",
    "frame_ingest",
    "keyframe_selection",
    "resize_preprocess",
    "reconstruction",
    "pointcloud_build",
    "pointcloud_filter_simplify",
    "meshing",
    "mesh_cleanup",
    "preview_export",
    "run_metadata_logging",
]


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/verify_phase2")
    summary_path = run_dir / "run_summary.json"
    log_path = run_dir / "run.jsonl"
    if not summary_path.exists():
        print(f"missing summary: {summary_path}", file=sys.stderr)
        return 1
    if not log_path.exists():
        print(f"missing log: {log_path}", file=sys.stderr)
        return 1

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    errors = summary.get("errors") or []
    if errors:
        print(f"run has errors: {errors}", file=sys.stderr)
        return 1
    warnings = summary.get("warnings") or []
    if warnings:
        print(f"default phase 2 run should not emit fallback warnings: {warnings}", file=sys.stderr)
        return 1

    config = summary.get("config") or {}
    if config.get("reconstruction", {}).get("mode") != "placeholder":
        print("phase 2 default verifier requires reconstruction.mode=placeholder", file=sys.stderr)
        return 1
    if config.get("meshing", {}).get("mode") != "poisson":
        print("phase 2 default verifier requires meshing.mode=poisson", file=sys.stderr)
        return 1

    artifacts = summary.get("artifacts") or {}
    missing = [name for name in REQUIRED_ARTIFACTS if name not in artifacts]
    if missing:
        print(f"missing artifact keys: {missing}", file=sys.stderr)
        return 1
    missing_paths = [path for path in artifacts.values() if not Path(path).exists()]
    if missing_paths:
        print(f"missing artifact files: {missing_paths}", file=sys.stderr)
        return 1

    stages = summary.get("stages") or []
    stage_names = [stage.get("name") for stage in stages]
    if stage_names != EXPECTED_STAGES:
        print(f"unexpected stage order: {stage_names}", file=sys.stderr)
        return 1
    bad_stages = [stage for stage in stages if stage.get("status") != "ok"]
    if bad_stages:
        print(f"phase 2 verifier expected all stages ok: {bad_stages}", file=sys.stderr)
        return 1

    if not summary.get("point_count"):
        print("point_count is missing or zero", file=sys.stderr)
        return 1
    if not summary.get("mesh_faces"):
        print("mesh_faces is missing or zero", file=sys.stderr)
        return 1

    print(f"Phase 2 run verified: {run_dir}")
    print(f"points: {summary.get('point_count')}")
    print(f"mesh faces: {summary.get('mesh_faces')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
