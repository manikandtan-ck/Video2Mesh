import json
import importlib.util
from pathlib import Path


def _load_verify_main():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "verify_phase2.py"
    spec = importlib.util.spec_from_file_location("verify_phase2", script_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.main


def test_verify_phase2_accepts_complete_default_run_dir(tmp_path, monkeypatch, capsys) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.jsonl").write_text("{}", encoding="utf-8")
    artifacts = {
        "config": run_dir / "config.used.yaml",
        "keyframes": run_dir / "keyframes.json",
        "mesh_glb": run_dir / "mesh.glb",
        "mesh_obj": run_dir / "mesh.obj",
        "pointcloud": run_dir / "pointcloud.ply",
        "poses": run_dir / "poses.json",
        "preview": run_dir / "preview.png",
        "reconstruction_points": run_dir / "points.npy",
    }
    for path in artifacts.values():
        path.write_text("ok", encoding="utf-8")
    stages = [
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
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "config": {
                    "reconstruction": {"mode": "placeholder"},
                    "meshing": {"mode": "poisson"},
                },
                "errors": [],
                "warnings": [],
                "point_count": 12,
                "mesh_faces": 3,
                "artifacts": {key: str(path) for key, path in artifacts.items()},
                "stages": [{"name": name, "status": "ok"} for name in stages],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["verify_phase2.py", str(run_dir)])

    main = _load_verify_main()
    assert main() == 0
    assert "Phase 2 run verified" in capsys.readouterr().out
