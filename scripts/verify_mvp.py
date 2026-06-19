"""Verify that a run directory satisfies the local MVP artifact contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path


REQUIRED_ARTIFACTS = [
    "pointcloud",
    "preview",
    "config",
    "keyframes",
    "reconstruction_points",
    "poses",
]


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/run_001")
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        print(f"missing summary: {summary_path}", file=sys.stderr)
        return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    errors = summary.get("errors") or []
    if errors:
        print(f"run has errors: {errors}", file=sys.stderr)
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
    if not summary.get("point_count"):
        print("point_count is missing or zero", file=sys.stderr)
        return 1
    print(f"MVP run verified: {run_dir}")
    print(f"points: {summary.get('point_count')}")
    print(f"mesh faces: {summary.get('mesh_faces')}")
    print(f"warnings: {len(summary.get('warnings') or [])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
