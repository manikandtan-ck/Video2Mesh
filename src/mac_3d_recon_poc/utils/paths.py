"""Path helpers for deterministic run directory creation."""

from __future__ import annotations

from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def next_run_dir(root: str | Path, prefix: str = "run") -> Path:
    root_path = ensure_dir(root)
    existing_numbers = []
    for child in root_path.iterdir():
        if child.is_dir() and child.name.startswith(f"{prefix}_"):
            suffix = child.name.removeprefix(f"{prefix}_")
            if suffix.isdigit():
                existing_numbers.append(int(suffix))
    next_number = max(existing_numbers, default=0) + 1
    return root_path / f"{prefix}_{next_number:03d}"
