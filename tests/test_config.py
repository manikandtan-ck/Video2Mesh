from pathlib import Path

import pytest
from pydantic import ValidationError

from mac_3d_recon_poc.config import AppConfig, load_config


def test_defaults_match_phase_one_contract() -> None:
    cfg = AppConfig()

    assert cfg.preprocessing.keyframes == 16
    assert cfg.preprocessing.resolution == 512
    assert cfg.reconstruction.mode == "placeholder"
    assert cfg.reconstruction.device == "cpu"
    assert cfg.meshing.mode == "poisson"


def test_default_yaml_loads() -> None:
    cfg = load_config(Path("configs/default.yaml"))

    assert cfg.pointcloud.max_points == 200_000
    assert cfg.meshing.export_formats == ["obj", "glb"]


def test_cli_style_overrides_win() -> None:
    cfg = load_config(
        Path("configs/default.yaml"),
        overrides={
            "input.path": "data/samples",
            "preprocessing.keyframes": 8,
            "reconstruction.mode": "colmap",
            "meshing.enabled": False,
        },
    )

    assert cfg.input.path == Path("data/samples")
    assert cfg.preprocessing.keyframes == 8
    assert cfg.reconstruction.mode == "colmap"
    assert cfg.meshing.enabled is False


def test_invalid_mode_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"reconstruction": {"mode": "cuda_only_magic"}})


def test_invalid_keyframe_count_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"preprocessing": {"keyframes": 0}})
