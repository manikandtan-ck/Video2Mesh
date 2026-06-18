"""Generate tiny deterministic sample frames for manual Phase 2 runs."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    out_dir = Path("data/samples")
    out_dir.mkdir(parents=True, exist_ok=True)
    for index in range(8):
        image = Image.new("RGB", (160, 120), (245, 245, 240))
        draw = ImageDraw.Draw(image)
        x = 14 + index * 14
        color = (40 + index * 20, 110, 190 - index * 10)
        draw.rectangle((x, 36, x + 42, 78), fill=color)
        draw.ellipse((90, 20 + index * 4, 126, 56 + index * 4), fill=(210, 80 + index * 10, 70))
        draw.text((8, 8), f"sample {index}", fill=(20, 20, 20))
        image.save(out_dir / f"sample_{index:03d}.png", "PNG")
    print(f"Wrote sample frames to {out_dir}")


if __name__ == "__main__":
    main()
