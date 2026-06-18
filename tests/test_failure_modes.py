import json

from typer.testing import CliRunner

from mac_3d_recon_poc.cli import app


def test_empty_input_dir(tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(empty),
            "--output",
            str(tmp_path / "run_empty"),
            "--no-mesh",
        ],
    )

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "no supported images" in result.output
    summary_path = tmp_path / "run_empty" / "run_summary.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    failed_stage = next(stage for stage in payload["stages"] if stage["status"] == "error")
    assert failed_stage["name"] == "frame_ingest"
    assert failed_stage["duration_s"] > 0
    assert failed_stage["peak_memory_mb"] is not None
