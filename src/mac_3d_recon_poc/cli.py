"""Typer CLI entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from mac_3d_recon_poc.config import load_config
from mac_3d_recon_poc.errors import ReconPocError
from mac_3d_recon_poc.utils.capabilities import collect_capabilities

app = typer.Typer(help="Mac 3D reconstruction proof-of-concept CLI.")


@app.command()
def run(
    source: Path = typer.Option(..., "--input", exists=True, help="Video file or image directory."),
    output: Optional[Path] = typer.Option(None, "--output", help="Run output directory."),
    keyframes: Optional[int] = typer.Option(None, "--keyframes", min=1, max=500),
    resolution: Optional[int] = typer.Option(None, "--resolution", min=1),
    mode: Optional[str] = typer.Option(None, "--mode", help="Reconstruction mode."),
    meshing_mode: Optional[str] = typer.Option(None, "--meshing-mode", help="Meshing mode."),
    max_points: Optional[int] = typer.Option(None, "--max-points", min=1, help="Maximum output points."),
    voxel_size: Optional[float] = typer.Option(None, "--voxel-size", min=0.000001, help="Voxel downsample size."),
    keep_largest_cluster: bool = typer.Option(
        False,
        "--keep-largest-cluster",
        help="Remove disconnected point clusters and keep the largest cluster.",
    ),
    cluster_eps: Optional[float] = typer.Option(None, "--cluster-eps", min=0.000001, help="Cluster cleanup radius."),
    min_cluster_points: Optional[int] = typer.Option(
        None,
        "--min-cluster-points",
        min=1,
        help="Minimum DBSCAN cluster size for cleanup.",
    ),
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
    if meshing_mode is not None:
        overrides["meshing.mode"] = meshing_mode
    if max_points is not None:
        overrides["pointcloud.max_points"] = max_points
    if voxel_size is not None:
        overrides["pointcloud.voxel_size"] = voxel_size
    if keep_largest_cluster:
        overrides["pointcloud.keep_largest_cluster"] = True
    if cluster_eps is not None:
        overrides["pointcloud.cluster_eps"] = cluster_eps
    if min_cluster_points is not None:
        overrides["pointcloud.min_cluster_points"] = min_cluster_points
    if no_mesh:
        overrides["meshing.enabled"] = False

    try:
        cfg = load_config(config, overrides=overrides)
        from mac_3d_recon_poc.pipeline.runner import run_pipeline

        summary = run_pipeline(cfg)
    except ReconPocError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Run complete: {summary.run_dir}")
    typer.echo(f"Summary: {summary.run_dir / 'run_summary.json'}")
    if summary.warnings:
        typer.echo(f"Warnings: {len(summary.warnings)}")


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
    from mac_3d_recon_poc.visualization.preview import render_preview

    rendered = render_preview(input_path, destination)
    if rendered is None:
        typer.echo("Preview renderer unavailable; export-only mode.")
    else:
        typer.echo(f"Preview written: {rendered}")


@app.command("clean-pointcloud")
def clean_pointcloud(
    input_path: Path = typer.Option(..., "--input", exists=True, dir_okay=False, help="Input PLY point cloud."),
    output_path: Path = typer.Option(..., "--output", help="Output cleaned PLY path."),
    max_points: int = typer.Option(200_000, "--max-points", min=1),
    voxel_size: float = typer.Option(0.01, "--voxel-size", min=0.000001),
    remove_outliers: bool = typer.Option(True, "--remove-outliers/--no-remove-outliers"),
    keep_largest_cluster: bool = typer.Option(False, "--keep-largest-cluster"),
    cluster_eps: float = typer.Option(0.08, "--cluster-eps", min=0.000001),
    min_cluster_points: int = typer.Option(20, "--min-cluster-points", min=1),
    metadata: Optional[Path] = typer.Option(None, "--metadata", help="Optional cleanup metadata JSON path."),
) -> None:
    """Clean an existing point cloud and write a new PLY artifact."""

    try:
        from mac_3d_recon_poc.pointcloud.cleanup import clean_point_cloud_file

        result = clean_point_cloud_file(
            input_path,
            output_path,
            remove_outliers=remove_outliers,
            keep_largest=keep_largest_cluster,
            cluster_eps=cluster_eps,
            min_cluster_points=min_cluster_points,
            voxel_size=voxel_size,
            max_points=max_points,
            metadata_path=metadata,
        )
    except ReconPocError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Cleaned point cloud: {output_path}")
    typer.echo(f"Points: {result['before']['num_points']} -> {result['after']['num_points']}")


@app.command("mesh-pointcloud")
def mesh_pointcloud(
    input_path: Path = typer.Option(..., "--input", exists=True, dir_okay=False, help="Input PLY point cloud."),
    output_dir: Path = typer.Option(..., "--output-dir", help="Output directory for mesh exports."),
    mode: str = typer.Option("poisson", "--mode", help="poisson, ball_pivoting, or meshflow."),
    depth: int = typer.Option(8, "--depth", min=1, help="Poisson depth."),
    metadata: Optional[Path] = typer.Option(None, "--metadata", help="Optional meshing metadata JSON path."),
) -> None:
    """Mesh an existing point cloud and write OBJ/GLB artifacts."""

    try:
        from mac_3d_recon_poc.meshing.run import mesh_point_cloud_file

        result = mesh_point_cloud_file(
            input_path,
            output_dir,
            mode=mode,
            depth=depth,
            metadata_path=metadata,
        )
    except ReconPocError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Meshed point cloud: {input_path}")
    typer.echo(f"Faces: {result['num_faces']}")
    for fmt, path in result["exports"].items():
        typer.echo(f"{fmt}: {path}")
    if result["warnings"]:
        typer.echo(f"Warnings: {len(result['warnings'])}")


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


@app.command()
def ui() -> None:
    """Launch the Streamlit UI."""

    import subprocess
    import sys

    app_path = Path(__file__).parent / "ui" / "app.py"
    try:
        raise typer.Exit(subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)]).returncode)
    except FileNotFoundError as exc:
        typer.echo("Error: Streamlit is not installed. Install the UI extra with: pip install -e '.[ui]'", err=True)
        raise typer.Exit(1) from exc


@app.command()
def doctor(as_json: bool = typer.Option(False, "--json", help="Emit machine-readable capability JSON.")) -> None:
    """Report local runtime and model capabilities."""

    import json

    capabilities = collect_capabilities()
    if as_json:
        typer.echo(json.dumps(capabilities, indent=2, sort_keys=True))
        return
    typer.echo(f"Python: {capabilities['python']}")
    typer.echo(f"Platform: {capabilities['platform']}")
    typer.echo("Dependencies:")
    for name, value in capabilities["dependencies"].items():
        typer.echo(f"  {name}: {value}")
    typer.echo("Models:")
    for name, value in capabilities["models"].items():
        status = "available" if value["available"] else "unavailable"
        typer.echo(f"  {name}: {status} - {value['notes']}")
