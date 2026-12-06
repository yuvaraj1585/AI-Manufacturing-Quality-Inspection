"""Step 4: Generate contact sheets for manual visual inspection of flagged images (read-only).

Usage (from project root):
    python backend/training/review_image_quality.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
except ImportError:
    print(
        "[ERROR] Pillow (PIL) is required to generate contact sheets.",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_QUALITY_REPORT = PROJECT_ROOT / "backend" / "training" / "reports" / "image_quality_report.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "backend" / "training" / "reports" / "visual_reviews"

THUMB_SIZE = (240, 240)
CELL_PADDING = 14
LABEL_HEIGHT = 54
GRID_COLS = 4
BATCH_SIZE = 20  # 4 columns x 5 rows per contact sheet

_METRIC_RE = re.compile(r"\(([^)]+)\)")


@dataclass(frozen=True)
class FlaggedItem:
    path: Path
    folder: str
    metric_text: str


def _extract_flagged_items(report: dict, prefix: str) -> list[FlaggedItem]:
    items: list[FlaggedItem] = []
    for entry in report.get("flagged_images", []):
        reasons = entry.get("reasons", [])
        matching = [r for r in reasons if str(r).startswith(prefix)]
        if not matching:
            continue
        match = _METRIC_RE.search(matching[0])
        metric_text = match.group(1) if match else ""
        items.append(
            FlaggedItem(
                path=Path(entry["path"]),
                folder=entry.get("folder", "unknown"),
                metric_text=metric_text,
            )
        )
    return items


def _truncate(text: str, max_len: int = 30) -> str:
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _render_contact_sheet(
    items: list[FlaggedItem],
    title: str,
    out_path: Path,
    cols: int = GRID_COLS,
) -> None:
    rows = max(1, math.ceil(len(items) / cols))
    cell_w = THUMB_SIZE[0] + CELL_PADDING * 2
    cell_h = THUMB_SIZE[1] + LABEL_HEIGHT + CELL_PADDING * 2
    header_h = 46

    canvas = Image.new("RGB", (cols * cell_w, header_h + rows * cell_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.rectangle([0, 0, canvas.width, header_h], fill=(30, 41, 59))
    draw.text((14, 15), title, fill=(255, 255, 255), font=font)

    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w + CELL_PADDING
        y0 = header_h + r * cell_h + CELL_PADDING

        # Card background
        draw.rectangle(
            [x0 - 4, y0 - 4, x0 + THUMB_SIZE[0] + 4, y0 + THUMB_SIZE[1] + LABEL_HEIGHT + 4],
            fill=(255, 255, 255),
            outline=(203, 213, 225),
        )

        # Load thumbnail from an in-memory copy (never modifies original)
        thumb_drawn = False
        if item.path.is_file():
            try:
                with Image.open(item.path) as img:
                    rgb = img.convert("RGB")
                    thumb = ImageOps.contain(rgb, THUMB_SIZE)
                    paste_x = x0 + (THUMB_SIZE[0] - thumb.width) // 2
                    paste_y = y0 + (THUMB_SIZE[1] - thumb.height) // 2
                    canvas.paste(thumb, (paste_x, paste_y))
                    thumb_drawn = True
            except (UnidentifiedImageError, OSError, ValueError):
                thumb_drawn = False

        if not thumb_drawn:
            draw.rectangle([x0, y0, x0 + THUMB_SIZE[0], y0 + THUMB_SIZE[1]], fill=(254, 226, 226))
            draw.text((x0 + 24, y0 + THUMB_SIZE[1] // 2 - 6), "MISSING / UNREADABLE", fill=(185, 28, 28), font=font)

        text_y = y0 + THUMB_SIZE[1] + 6
        draw.text((x0 + 2, text_y), _truncate(item.path.name, 32), fill=(15, 23, 42), font=font)
        draw.text((x0 + 2, text_y + 15), f"Folder: {item.folder}", fill=(71, 85, 105), font=font)
        if item.metric_text:
            draw.text((x0 + 2, text_y + 30), item.metric_text, fill=(180, 83, 9), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def generate_visual_reviews(
    quality_report_path: Path = DEFAULT_QUALITY_REPORT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Create contact sheets for potentially blurry and low-contrast images."""
    if not quality_report_path.is_file():
        raise FileNotFoundError(
            f"Image quality report not found at '{quality_report_path}'. Run Step 3 (analyze_image_quality.py) first."
        )

    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)

    blurry_items = _extract_flagged_items(report, "potentially_blurry")
    low_contrast_items = _extract_flagged_items(report, "low_contrast")

    generated: dict[str, list[str]] = {"blurry": [], "low_contrast": []}

    for category_key, label, items in (
        ("blurry", "Potentially Blurry Images", blurry_items),
        ("low_contrast", "Low-Contrast Images", low_contrast_items),
    ):
        if not items:
            continue
        total_batches = math.ceil(len(items) / batch_size)
        for batch_idx in range(total_batches):
            chunk = items[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            out_file = output_dir / f"{category_key}_batch_{batch_idx + 1:02d}.png"
            title = (
                f"{label} — Batch {batch_idx + 1}/{total_batches} "
                f"({len(chunk)} of {len(items)} images)"
            )
            _render_contact_sheet(chunk, title, out_file)
            generated[category_key].append(str(out_file))
            print(f"  Saved contact sheet: {out_file}", flush=True)

    return {
        "quality_report_path": str(quality_report_path),
        "output_dir": str(output_dir),
        "blurry_count": len(blurry_items),
        "low_contrast_count": len(low_contrast_items),
        "contact_sheets": generated,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate visual review contact sheets for flagged images (Step 4).")
    parser.add_argument("--report-path", default=str(DEFAULT_QUALITY_REPORT), help="Path to image_quality_report.json")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for contact sheets")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Thumbnails per contact sheet")
    args = parser.parse_args()

    print("[*] Generating visual review contact sheets...", flush=True)
    try:
        summary = generate_visual_reviews(
            quality_report_path=Path(args.report_path),
            output_dir=Path(args.output_dir),
            batch_size=max(1, args.batch_size),
        )
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1

    print("\n========== VISUAL INSPECTION REVIEW ==========", flush=True)
    print(f"Potentially blurry images: {summary['blurry_count']} ({len(summary['contact_sheets']['blurry'])} sheet(s))", flush=True)
    print(f"Low-contrast images:       {summary['low_contrast_count']} ({len(summary['contact_sheets']['low_contrast'])} sheet(s))", flush=True)
    print(f"Output directory:          {summary['output_dir']}", flush=True)
    print("========== VISUAL REVIEW COMPLETE ==========", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
