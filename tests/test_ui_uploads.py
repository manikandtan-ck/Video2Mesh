from io import BytesIO

import pytest

from mac_3d_recon_poc.ui.app import save_uploaded_inputs


class Upload(BytesIO):
    def __init__(self, name: str, data: bytes) -> None:
        super().__init__(data)
        self.name = name

    def getvalue(self) -> bytes:
        return super().getvalue()


def test_save_single_uploaded_video(tmp_path) -> None:
    saved = save_uploaded_inputs([Upload("clip.mp4", b"video")], tmp_path)

    assert saved.name == "clip.mp4"
    assert saved.read_bytes() == b"video"


def test_save_multiple_uploaded_images_as_directory(tmp_path) -> None:
    saved = save_uploaded_inputs(
        [
            Upload("a.png", b"a"),
            Upload("b.jpg", b"b"),
        ],
        tmp_path,
    )

    assert saved.is_dir()
    assert sorted(path.name for path in saved.iterdir()) == ["0000_a.png", "0001_b.jpg"]


def test_reject_mixed_uploads(tmp_path) -> None:
    with pytest.raises(ValueError, match="not a mix"):
        save_uploaded_inputs([Upload("clip.mp4", b"v"), Upload("frame.png", b"i")], tmp_path)
