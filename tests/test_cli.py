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


def test_preview_cli_reports_export_only_without_placeholder(tmp_path, monkeypatch) -> None:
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
    assert "Preview renderer unavailable" in result.output
    assert not screenshot.exists()
