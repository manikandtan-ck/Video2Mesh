import json

import numpy as np
import pytest

from mac_3d_recon_poc.config import load_config
from mac_3d_recon_poc.io.video import extract_frames
from mac_3d_recon_poc.pipeline.runner import run_pipeline
from mac_3d_recon_poc.pipeline.stages import STAGE_SEQUENCE


def test_end_to_end_placeholder(tmp_path, synthetic_frames, monkeypatch) -> None:
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)
    cfg = load_config(
        overrides={
            "input.path": synthetic_frames,
            "output.root": tmp_path / "run_001",
            "output.explicit": True,
            "preprocessing.keyframes": 4,
            "preprocessing.resolution": 64,
            "pointcloud.max_points": 500,
            "pointcloud.voxel_size": 0.04,
            "meshing.enabled": False,
        }
    )

    summary = run_pipeline(cfg)
    summary_path = summary.run_dir / "run_summary.json"

    assert (summary.run_dir / "pointcloud.ply").exists()
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["point_count"] <= 500
    assert payload["artifacts"]["pointcloud"].endswith("pointcloud.ply")
    assert payload["artifacts"]["preview"].endswith("preview.png")
    assert (summary.run_dir / "preview.png").exists()
    assert payload["errors"] == []
    assert [stage["name"] for stage in payload["stages"]] == [stage.name for stage in STAGE_SEQUENCE]
    statuses = {stage["name"]: stage["status"] for stage in payload["stages"]}
    assert statuses["meshing"] == "skipped"
    assert statuses["mesh_cleanup"] == "skipped"


def test_video_ingest_and_runner_path(tmp_path, monkeypatch) -> None:
    pytest.importorskip("open3d")
    video_path = _write_tiny_video(tmp_path)
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)

    extracted = extract_frames(video_path, tmp_path / "extracted")

    assert len(extracted) == 6
    assert extracted[0].path.exists()
    assert extracted[1].timestamp_s > extracted[0].timestamp_s

    cfg = load_config(
        overrides={
            "input.path": video_path,
            "output.root": tmp_path / "run_video",
            "output.explicit": True,
            "preprocessing.keyframes": 3,
            "preprocessing.resolution": 48,
            "pointcloud.max_points": 400,
            "pointcloud.voxel_size": 0.05,
            "meshing.enabled": False,
        }
    )

    summary = run_pipeline(cfg)
    payload = json.loads((summary.run_dir / "run_summary.json").read_text(encoding="utf-8"))

    assert (summary.run_dir / "frames" / "frame_00000.png").exists()
    assert payload["point_count"] <= 400
    assert payload["errors"] == []


def test_default_meshing_path_exports_meshes(tmp_path, synthetic_frames, monkeypatch) -> None:
    pytest.importorskip("open3d")
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)
    cfg = load_config(
        overrides={
            "input.path": synthetic_frames,
            "output.root": tmp_path / "run_mesh",
            "output.explicit": True,
            "preprocessing.keyframes": 4,
            "preprocessing.resolution": 64,
            "pointcloud.max_points": 1200,
            "pointcloud.voxel_size": 0.03,
            "pointcloud.remove_outliers": False,
            "meshing.depth": 4,
        }
    )

    summary = run_pipeline(cfg)
    payload = json.loads((summary.run_dir / "run_summary.json").read_text(encoding="utf-8"))

    assert payload["mesh_faces"] > 0
    assert payload["artifacts"]["mesh_obj"].endswith("mesh.obj")
    assert payload["artifacts"]["mesh_glb"].endswith("mesh.glb")
    assert (summary.run_dir / "mesh.obj").exists()
    assert (summary.run_dir / "mesh.glb").exists()
    assert payload["errors"] == []


def test_dvlt_mode_falls_back_to_placeholder(tmp_path, synthetic_frames, monkeypatch) -> None:
    pytest.importorskip("open3d")
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)
    cfg = load_config(
        overrides={
            "input.path": synthetic_frames,
            "output.root": tmp_path / "run_dvlt_fallback",
            "output.explicit": True,
            "reconstruction.mode": "dvlt",
            "preprocessing.keyframes": 3,
            "preprocessing.resolution": 64,
            "pointcloud.max_points": 300,
            "pointcloud.voxel_size": 0.05,
            "meshing.enabled": False,
        }
    )

    summary = run_pipeline(cfg)
    payload = json.loads((summary.run_dir / "run_summary.json").read_text(encoding="utf-8"))

    assert (summary.run_dir / "pointcloud.ply").exists()
    assert payload["config"]["reconstruction"]["mode"] == "dvlt"
    assert payload["errors"] == []
    assert any("falling back to placeholder" in warning for warning in payload["warnings"])


def test_meshflow_mode_falls_back_to_open3d(tmp_path, synthetic_frames, monkeypatch) -> None:
    pytest.importorskip("open3d")
    monkeypatch.delenv("RECON_POC_ENABLE_OFFSCREEN_RENDER", raising=False)
    cfg = load_config(
        overrides={
            "input.path": synthetic_frames,
            "output.root": tmp_path / "run_meshflow_fallback",
            "output.explicit": True,
            "preprocessing.keyframes": 3,
            "preprocessing.resolution": 64,
            "pointcloud.max_points": 400,
            "pointcloud.voxel_size": 0.05,
            "pointcloud.remove_outliers": False,
            "meshing.mode": "meshflow",
            "meshing.depth": 4,
        }
    )

    summary = run_pipeline(cfg)
    payload = json.loads((summary.run_dir / "run_summary.json").read_text(encoding="utf-8"))

    assert payload["config"]["meshing"]["mode"] == "meshflow"
    assert payload["mesh_faces"] > 0
    assert payload["errors"] == []
    assert any("falling back to Open3D poisson" in warning for warning in payload["warnings"])


def _write_tiny_video(tmp_path):
    cv2 = pytest.importorskip("cv2")

    video_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (64, 48),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV video writer is unavailable")
    try:
        for index in range(6):
            frame = np.full((48, 64, 3), 235, dtype=np.uint8)
            cv2.rectangle(frame, (6 + index * 3, 10), (24 + index * 3, 30), (60, 120, 200), -1)
            cv2.circle(frame, (44, 14 + index * 2), 8, (180, 70, 90), -1)
            writer.write(frame)
    finally:
        writer.release()
    return video_path
