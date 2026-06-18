import json

from mac_3d_recon_poc.io.images import ingest_images
from mac_3d_recon_poc.preprocessing.keyframes import select_keyframes, write_keyframe_manifest


def test_uniform_count(tmp_path, synthetic_frames) -> None:
    frames = ingest_images(synthetic_frames, tmp_path / "frames")

    keyframes = select_keyframes(frames, 4, tmp_path / "keyframes", sampling="uniform")

    assert len(keyframes) == 4
    assert [keyframe.index for keyframe in keyframes] == [0, 1, 2, 3]
    assert all(keyframe.path.exists() for keyframe in keyframes)


def test_manifest_schema(tmp_path, synthetic_frames) -> None:
    frames = ingest_images(synthetic_frames, tmp_path / "frames")
    keyframes = select_keyframes(frames, 3, tmp_path / "keyframes", sampling="uniform")

    manifest = write_keyframe_manifest(keyframes, "run_001", synthetic_frames, tmp_path / "keyframes.json")
    payload = json.loads(manifest.read_text(encoding="utf-8"))

    assert payload["run_id"] == "run_001"
    assert payload["source"] == str(synthetic_frames)
    assert len(payload["frames"]) == 3
    assert {"index", "source_frame", "timestamp_s", "path", "score"} <= set(payload["frames"][0])
