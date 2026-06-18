import numpy as np

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.io.images import ingest_images
from mac_3d_recon_poc.preprocessing.keyframes import select_keyframes
from mac_3d_recon_poc.reconstruction.placeholder import PlaceholderReconstructionModel


def test_placeholder_deterministic(tmp_path, synthetic_frames) -> None:
    frames = ingest_images(synthetic_frames, tmp_path / "frames")
    keyframes = select_keyframes(frames, 4, tmp_path / "keyframes", sampling="uniform")
    model = PlaceholderReconstructionModel()
    cfg = AppConfig()

    first = model.run(keyframes, tmp_path / "first", cfg)
    second = model.run(keyframes, tmp_path / "second", cfg)

    assert np.array_equal(np.load(first.points_path), np.load(second.points_path))
