"""Typer CLI entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from mac_3d_recon_poc.config import load_config
from mac_3d_recon_poc.errors import ReconPocError
from mac_3d_recon_poc.pipeline.runner import run_pipeline
from mac_3d_recon_poc.visualization.preview import render_preview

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
    """Run the placeholder reconstruction pipeline."""

    overrides: dict[str, object] = {
        "input.path": source,
        "output.overwrite": overwrite,
    }
    if output is not None:
        overrides["output.root"] = output
        overrides["output.explicit"] = True
    if keyframes is not None:
        overrides["preprocessing.keyframes"] = keyframes
    if resolution is not None:
        overrides["preprocessing.resolution"] = resolution
    if mode is not None:
        overrides["reconstruction.mode"] = mode
    if no_mesh:
        overrides["meshing.enabled"] = False

    try:
        cfg = load_config(config, overrides=overrides)
        summary = run_pipeline(cfg)
    except ReconPocError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Run complete: {summary.run_dir}")
    typer.echo(f"Summary: {summary.run_dir / 'run_summary.json'}")


@app.command()
def preview(
    input_path: Path = typer.Option(..., "--input", exists=True, help="PLY/OBJ/GLB artifact."),
    screenshot: Optional[Path] = typer.Option(None, "--screenshot", help="Optional screenshot path."),
) -> None:
    """Attempt to render a preview PNG for a PLY/OBJ/GLB artifact."""

    suffix = input_path.suffix.lower()
    if suffix not in {".ply", ".obj", ".glb"}:
        raise typer.BadParameter("preview input must be .ply, .obj, or .glb")
    destination = screenshot or input_path.with_name(f"{input_path.stem}.preview.png")
    rendered = render_preview(input_path, destination)
    if rendered is None:
        typer.echo("Preview renderer unavailable; export-only mode.")
    else:
        typer.echo(f"Preview written: {rendered}")


@app.command()
def inspect(
    run_dir: Path = typer.Option(..., "--run", exists=True, file_okay=False, help="Run directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON when implemented."),
) -> None:
    """Inspect a run summary."""

    import json

    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        typer.echo(f"Error: run summary not found: {summary_path}", err=True)
        raise typer.Exit(1)
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if as_json:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    typer.echo(f"Run: {payload.get('run_id', run_dir.name)}")
    typer.echo(f"Device: {payload.get('device')}")
    typer.echo(f"Point count: {payload.get('point_count')}")
    typer.echo(f"Mesh faces: {payload.get('mesh_faces')}")
    typer.echo("Artifacts:")
    for name, path in payload.get("artifacts", {}).items():
        typer.echo(f"  {name}: {path}")
    errors = payload.get("errors") or []
    if errors:
        typer.echo("Errors:")
        for error in errors:
            typer.echo(f"  {error}")
