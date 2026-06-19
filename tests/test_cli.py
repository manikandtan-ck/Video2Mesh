import json

from typer.testing import CliRunner

from mac_3d_recon_poc.cli import app
from mac_3d_recon_poc.pipeline.stages import STAGE_SEQUENCE


def test_run_creates_run_dir(tmp_path, synthetic_frames, monkeypatch) -> None:
    runner = CliRunner()
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)

    result = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(synthetic_frames),
            "--output",
            str(tmp_path / "run_cli"),
            "--keyframes",
            "4",
            "--resolution",
            "64",
            "--no-mesh",
            "--overwrite",
        ],
    )

    assert result.exit_code == 0, result.output
    run_dir = tmp_path / "run_cli"
    assert (run_dir / "pointcloud.ply").exists()
    assert (run_dir / "run_summary.json").exists()

    inspect_result = runner.invoke(app, ["inspect", "--run", str(run_dir), "--json"])
    assert inspect_result.exit_code == 0, inspect_result.output
    payload = json.loads(inspect_result.output)
    assert [stage["name"] for stage in payload["stages"]] == [stage.name for stage in STAGE_SEQUENCE]
    statuses = {stage["name"]: stage["status"] for stage in payload["stages"]}
    assert statuses["meshing"] == "skipped"
    assert statuses["mesh_cleanup"] == "skipped"


def test_run_accepts_cleanup_flags(tmp_path, synthetic_frames, monkeypatch) -> None:
    runner = CliRunner()
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)
    run_dir = tmp_path / "run_cleanup_cli"

    result = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(synthetic_frames),
            "--output",
            str(run_dir),
            "--keyframes",
            "4",
            "--resolution",
            "64",
            "--max-points",
            "300",
            "--voxel-size",
            "0.05",
            "--keep-largest-cluster",
            "--cluster-eps",
            "0.2",
            "--min-cluster-points",
            "5",
            "--no-mesh",
            "--overwrite",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert payload["point_count"] <= 300
    assert payload["config"]["pointcloud"]["keep_largest_cluster"] is True
    assert payload["config"]["pointcloud"]["cluster_eps"] == 0.2
    assert payload["config"]["pointcloud"]["min_cluster_points"] == 5


def test_preview_cli_writes_fallback_png(tmp_path, monkeypatch) -> None:
    runner = CliRunner()
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)
    artifact = tmp_path / "artifact.ply"
    artifact.write_text("ply\n", encoding="utf-8")
    screenshot = tmp_path / "preview.png"

    result = runner.invoke(
        app,
        [
            "preview",
            "--input",
            str(artifact),
            "--screenshot",
            str(screenshot),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Preview written:" in result.output
    assert screenshot.exists()


def test_clean_pointcloud_cli(tmp_path) -> None:
    import numpy as np
    import pytest

    o3d = pytest.importorskip("open3d")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array([[0, 0, 0], [0.01, 0, 0], [5, 0, 0]], dtype=float))
    source = tmp_path / "source.ply"
    output = tmp_path / "cleaned.ply"
    metadata = tmp_path / "cleaned.json"
    assert o3d.io.write_point_cloud(str(source), pcd)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "clean-pointcloud",
            "--input",
            str(source),
            "--output",
            str(output),
            "--metadata",
            str(metadata),
            "--max-points",
            "2",
            "--no-remove-outliers",
        ],
    )

    assert result.exit_code == 0, result.output
    assert output.exists()
    assert metadata.exists()


def test_mesh_pointcloud_cli(tmp_path) -> None:
    import pytest

    o3d = pytest.importorskip("open3d")
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=8)
    mesh.compute_vertex_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=200)
    source = tmp_path / "source.ply"
    out_dir = tmp_path / "mesh"
    metadata = out_dir / "mesh.json"
    assert o3d.io.write_point_cloud(str(source), pcd)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "mesh-pointcloud",
            "--input",
            str(source),
            "--output-dir",
            str(out_dir),
            "--depth",
            "4",
            "--metadata",
            str(metadata),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (out_dir / "mesh.obj").exists()
    assert (out_dir / "mesh.glb").exists()
    assert metadata.exists()


def test_doctor_json_reports_model_boundaries() -> None:
    runner = CliRunner()

    result = runner.invoke(app, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["models"]["placeholder_reconstruction"]["available"] is True
    assert payload["models"]["nvidia_dvlt_dejaview"]["available"] is False
    assert payload["models"]["meta_meshflow"]["available"] is False
