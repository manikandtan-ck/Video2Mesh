"""Typer CLI entrypoint.

The pipeline commands are intentionally stubbed in phase one. Keeping the
entrypoint importable lets packaging and CLI wiring fail early during scaffold
work while later milestones fill in behavior.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from mac_3d_recon_poc.config import load_config

app = typer.Typer(help="Mac 3D reconstruction proof-of-concept CLI.")


@app.command()
def run(
    source: Path = typer.Option(..., "--input", exists=True, help="Video file or image directory."),
    output: Optional[Path] = typer.Option(None, "--output", help="Run output directory."),
    keyframes: Optional[int] = typer.Option(None, "--keyframes", min=1, max=500),
    resolution: Optional[int] = typer.Option(None, "--resolution", min=1),
    mode: Optional[str] = typer.Option(None, "--mode", help="Reconstruction mode."),
    config: Optional[Path] = typer.Option(None, "--config", exists=True, dir_okay=False),
    no_mesh: bool = typer.Option(False, "--no-mesh", help="Skip meshing stage."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing output."),
) -> None:
    """Validate config and report that runtime stages are not implemented yet."""

    overrides: dict[str, object] = {
        "input.path": source,
        "output.overwrite": overwrite,
    }
    if output is not None:
        overrides["output.root"] = output
    if keyframes is not None:
        overrides["preprocessing.keyframes"] = keyframes
    if resolution is not None:
        overrides["preprocessing.resolution"] = resolution
    if mode is not None:
        overrides["reconstruction.mode"] = mode
    if no_mesh:
        overrides["meshing.enabled"] = False

    cfg = load_config(config, overrides=overrides)
    typer.echo(f"Configuration valid. Pipeline runner is not implemented yet. Input: {cfg.input.path}")


@app.command()
def preview(
    input_path: Path = typer.Option(..., "--input", exists=True, help="PLY/OBJ/GLB artifact."),
    screenshot: Optional[Path] = typer.Option(None, "--screenshot", help="Optional screenshot path."),
) -> None:
    """Placeholder for artifact preview."""

    suffix = input_path.suffix.lower()
    if suffix not in {".ply", ".obj", ".glb"}:
        raise typer.BadParameter("preview input must be .ply, .obj, or .glb")
    typer.echo(f"Preview is not implemented yet for {input_path}. Screenshot: {screenshot}")


@app.command()
def inspect(
    run_dir: Path = typer.Option(..., "--run", exists=True, file_okay=False, help="Run directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON when implemented."),
) -> None:
    """Placeholder for run metadata inspection."""

    typer.echo(f"Inspect is not implemented yet for {run_dir}. JSON: {as_json}")
