"""Generate clearly synthetic placeholder images for trying out the upload UI.

These are plain coloured shapes, NOT real oil-filter photos and NOT defect examples.
Output: scripts/sample_images/   (ignored by git)

    python scripts/create_test_images.py [count]
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

count = int(sys.argv[1]) if len(sys.argv) > 1 else 12
out = Path(__file__).resolve().parent / "sample_images"
out.mkdir(exist_ok=True)

formats = [("png", "PNG"), ("jpg", "JPEG"), ("webp", "WEBP")]
for i in range(count):
    ext, fmt = formats[i % 3]
    img = Image.new("RGB", (640, 480), (40 + i * 15 % 200, 90, 140))
    draw = ImageDraw.Draw(img)
    draw.ellipse((160 + i * 6, 100, 480 - i * 6, 380), outline=(255, 255, 255), width=8)
    draw.text((20, 20), f"synthetic test image {i + 1}", fill=(255, 255, 255))
    img.save(out / f"synthetic_{i + 1:02d}.{ext}", format=fmt)
print(f"Wrote {count} images to {out}")
