import json
import importlib.util
from pathlib import Path


def _load_verify_main():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "verify_mvp.py"
    spec = importlib.util.spec_from_file_location("verify_mvp", script_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.main


def test_verify_mvp_accepts_complete_run_dir(tmp_path, monkeypatch, capsys) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    artifacts = {
        "pointcloud": run_dir / "pointcloud.ply",
        "preview": run_dir / "preview.png",
        "config": run_dir / "config.used.yaml",
        "keyframes": run_dir / "keyframes.json",
        "reconstruction_points": run_dir / "points.npy",
        "poses": run_dir / "poses.json",
    }
    for path in artifacts.values():
        path.write_text("ok", encoding="utf-8")
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "errors": [],
                "warnings": ["fallback"],
                "point_count": 12,
                "mesh_faces": 3,
                "artifacts": {key: str(path) for key, path in artifacts.items()},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["verify_mvp.py", str(run_dir)])

    main = _load_verify_main()
    assert main() == 0
    assert "MVP run verified" in capsys.readouterr().out
