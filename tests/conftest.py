from pathlib import Path

import pytest
from PIL import Image, ImageDraw


@pytest.fixture()
def synthetic_frames(tmp_path) -> Path:
    frames_dir = tmp_path / "images"
    frames_dir.mkdir()
    for index in range(8):
        image = Image.new("RGB", (96, 72), (240, 240, 235))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8 + index * 4, 20, 36 + index * 4, 48), fill=(40, 100 + index * 10, 180))
        draw.ellipse((54, 12 + index * 2, 78, 36 + index * 2), fill=(200, 80, 60 + index * 15))
        image.save(frames_dir / f"frame_{index:03d}.png", "PNG")
    return frames_dir
