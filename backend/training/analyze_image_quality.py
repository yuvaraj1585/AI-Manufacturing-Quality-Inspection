"""Step 3: Image dimensions, format, color mode, and quality screening (read-only).

Usage (from project root):
    python backend/training/analyze_image_quality.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError
except ImportError:
    print(
        "[ERROR] Pillow (PIL) is required to analyze images but is not installed in this environment.",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(1)

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.inspect_dataset import (  # noqa: E402
    CATEGORIES,
    DEFAULT_DATASET_DIR,
    SPLITS,
    SUPPORTED_EXTENSIONS,
)

DEFAULT_REPORT_PATH = PROJECT_ROOT / "backend" / "training" / "reports" / "image_quality_report.json"

# Screening thresholds (indicators only — images are never modified or rejected).
SMALL_DIM_THRESHOLD = 224
MIN_ASPECT_RATIO = 0.5
MAX_ASPECT_RATIO = 2.0
DARK_MEAN_THRESHOLD = 40.0
BRIGHT_MEAN_THRESHOLD = 215.0
LOW_CONTRAST_STD_THRESHOLD = 20.0
BLUR_LAPLACIAN_VAR_THRESHOLD = 50.0

FORMAT_KEYS = ("JPG", "JPEG", "PNG", "BMP", "WEBP")


def _quality_backend_name() -> str:
    if cv2 is not None and np is not None:
        return "opencv+numpy+pillow"
    if np is not None:
        return "numpy+pillow"
    return "pillow-only"


def _compute_quality_metrics(img: Image.Image) -> tuple[float, float, float]:
    """Return (brightness_mean, contrast_std, laplacian_variance) on an in-memory grayscale copy."""
    gray_img = img.convert("L")

    if cv2 is not None and np is not None:
        arr = np.asarray(gray_img, dtype=np.uint8)
        brightness = float(arr.mean())
        contrast = float(arr.std())
        lap_var = float(cv2.Laplacian(arr, cv2.CV_64F).var())
        return brightness, contrast, lap_var

    if np is not None:
        arr = np.asarray(gray_img, dtype=np.float64)
        brightness = float(arr.mean())
        contrast = float(arr.std())
        if arr.shape[0] < 3 or arr.shape[1] < 3:
            return brightness, contrast, 0.0
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        lap_var = float(lap.var())
        return brightness, contrast, lap_var

    stat = ImageStat.Stat(gray_img)
    brightness = float(stat.mean[0])
    contrast = float(stat.stddev[0])
    # Fallback 3x3 Laplacian approximation using Pillow's Kernel filter (offset 128 to avoid clipping negatives).
    lap_img = gray_img.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128))
    lap_var = float(ImageStat.Stat(lap_img).var[0])
    return brightness, contrast, lap_var


def _empty_bucket() -> dict:
    return {
        "total_images": 0,
        "unreadable_images": 0,
        "widths": [],
        "heights": [],
        "aspect_ratios": [],
        "resolutions": Counter(),
        "formats": Counter({k: 0 for k in FORMAT_KEYS}),
        "color_modes": Counter(),
        "brightness_values": [],
        "contrast_values": [],
        "blur_values": [],
        "flags": {
            "unusually_small": [],
            "unusual_aspect_ratio": [],
            "potentially_dark": [],
            "potentially_bright": [],
            "low_contrast": [],
            "potentially_blurry": [],
        },
        "unreadable_files": [],
    }


def _summarize_bucket(bucket: dict) -> dict:
    widths = bucket["widths"]
    heights = bucket["heights"]
    aspects = bucket["aspect_ratios"]
    n = bucket["total_images"]

    def _stats(vals: list[float]) -> dict:
        if not vals:
            return {"min": None, "max": None, "avg": None}
        return {
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
            "avg": round(sum(vals) / len(vals), 3),
        }

    modes = dict(bucket["color_modes"])
    known_modes = {"RGB", "RGBA", "L", "P"}
    other_mode_count = sum(cnt for mode, cnt in modes.items() if mode not in known_modes)

    return {
        "total_images": n,
        "unreadable_images": bucket["unreadable_images"],
        "dimensions": {
            "min_width": min(widths) if widths else None,
            "max_width": max(widths) if widths else None,
            "avg_width": round(sum(widths) / len(widths), 1) if widths else None,
            "min_height": min(heights) if heights else None,
            "max_height": max(heights) if heights else None,
            "avg_height": round(sum(heights) / len(heights), 1) if heights else None,
        },
        "aspect_ratio": _stats(aspects),
        "resolution_distribution": [
            {"resolution": res, "count": cnt}
            for res, cnt in bucket["resolutions"].most_common()
        ],
        "format_distribution": {k: bucket["formats"].get(k, 0) for k in FORMAT_KEYS},
        "color_mode_distribution": {
            "RGB": modes.get("RGB", 0),
            "RGBA": modes.get("RGBA", 0),
            "Grayscale_L": modes.get("L", 0),
            "Palette_P": modes.get("P", 0),
            "Other": other_mode_count,
            "raw_modes": modes,
        },
        "quality_indicators": {
            "brightness_mean": _stats(bucket["brightness_values"]),
            "contrast_std": _stats(bucket["contrast_values"]),
            "blur_laplacian_var": _stats(bucket["blur_values"]),
            "flagged_counts": {k: len(v) for k, v in bucket["flags"].items()},
        },
    }


def analyze_image_quality(dataset_dir: Path, verbose: bool = True) -> dict:
    """Run Step 3 read-only image dimension, format, mode, and quality analysis."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    overall = _empty_bucket()
    folder_buckets: dict[str, dict] = {}
    missing_directories: list[str] = []
    flagged_images: list[dict] = []

    folder_files: list[tuple[str, str, str, list[Path]]] = []
    total_to_scan = 0
    for split in SPLITS:
        for category in CATEGORIES:
            key = f"{split}/{category}"
            folder = dataset_dir / split / category
            folder_buckets[key] = _empty_bucket()
            if not folder.exists() or not folder.is_dir():
                missing_directories.append(key)
                continue
            files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
            folder_files.append((split, category, key, files))
            total_to_scan += len(files)

    processed = 0
    step_interval = max(1, min(200, total_to_scan // 8 or 1))

    for split, category, key, files in folder_files:
        fb = folder_buckets[key]
        for file_path in files:
            processed += 1
            ext_key = file_path.suffix.lstrip(".").upper()
            try:
                with Image.open(file_path) as img:
                    img.load()
                    width, height = img.size
                    mode = img.mode
                    brightness, contrast, lap_var = _compute_quality_metrics(img)
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
                reason = str(exc) or exc.__class__.__name__
                for b in (overall, fb):
                    b["unreadable_images"] += 1
                    b["unreadable_files"].append({"path": str(file_path.resolve()), "reason": reason})
                flagged_images.append({
                    "path": str(file_path.resolve()),
                    "folder": key,
                    "reasons": [f"unreadable: {reason}"],
                })
                continue

            aspect = width / height if height else 0.0
            res_str = f"{width}x{height}"
            reasons: list[str] = []

            if width < SMALL_DIM_THRESHOLD or height < SMALL_DIM_THRESHOLD:
                reasons.append(f"unusually_small ({res_str})")
            if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
                reasons.append(f"unusual_aspect_ratio ({aspect:.2f})")
            if brightness < DARK_MEAN_THRESHOLD:
                reasons.append(f"potentially_dark (mean={brightness:.1f})")
            if brightness > BRIGHT_MEAN_THRESHOLD:
                reasons.append(f"potentially_bright (mean={brightness:.1f})")
            if contrast < LOW_CONTRAST_STD_THRESHOLD:
                reasons.append(f"low_contrast (std={contrast:.1f})")
            if lap_var < BLUR_LAPLACIAN_VAR_THRESHOLD:
                reasons.append(f"potentially_blurry (lap_var={lap_var:.1f})")

            for b in (overall, fb):
                b["total_images"] += 1
                b["widths"].append(width)
                b["heights"].append(height)
                b["aspect_ratios"].append(aspect)
                b["resolutions"][res_str] += 1
                if ext_key in b["formats"]:
                    b["formats"][ext_key] += 1
                b["color_modes"][mode] += 1
                b["brightness_values"].append(brightness)
                b["contrast_values"].append(contrast)
                b["blur_values"].append(lap_var)

                resolved = str(file_path.resolve())
                if width < SMALL_DIM_THRESHOLD or height < SMALL_DIM_THRESHOLD:
                    b["flags"]["unusually_small"].append(resolved)
                if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
                    b["flags"]["unusual_aspect_ratio"].append(resolved)
                if brightness < DARK_MEAN_THRESHOLD:
                    b["flags"]["potentially_dark"].append(resolved)
                if brightness > BRIGHT_MEAN_THRESHOLD:
                    b["flags"]["potentially_bright"].append(resolved)
                if contrast < LOW_CONTRAST_STD_THRESHOLD:
                    b["flags"]["low_contrast"].append(resolved)
                if lap_var < BLUR_LAPLACIAN_VAR_THRESHOLD:
                    b["flags"]["potentially_blurry"].append(resolved)

            if reasons:
                flagged_images.append({
                    "path": str(file_path.resolve()),
                    "folder": key,
                    "reasons": reasons,
                })

            if verbose and (processed % step_interval == 0 or processed == total_to_scan):
                print(f"  Analyzed: {processed}/{total_to_scan} images...", flush=True)

    overall_summary = _summarize_bucket(overall)
    folder_summaries = {k: _summarize_bucket(v) for k, v in folder_buckets.items()}

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "dependencies_used": {
            "pillow": True,
            "opencv": cv2 is not None,
            "numpy": np is not None,
            "quality_backend": _quality_backend_name(),
        },
        "screening_thresholds": {
            "note": "Screening indicators only; no images are rejected or modified.",
            "small_dimension_px": SMALL_DIM_THRESHOLD,
            "aspect_ratio_range": [MIN_ASPECT_RATIO, MAX_ASPECT_RATIO],
            "dark_mean_below": DARK_MEAN_THRESHOLD,
            "bright_mean_above": BRIGHT_MEAN_THRESHOLD,
            "low_contrast_std_below": LOW_CONTRAST_STD_THRESHOLD,
            "blur_laplacian_var_below": BLUR_LAPLACIAN_VAR_THRESHOLD,
        },
        "missing_directories": missing_directories,
        "overall": overall_summary,
        "folders": folder_summaries,
        "flagged_images": flagged_images,
        "unreadable_files": overall["unreadable_files"],
    }


def format_terminal_report(report: dict) -> str:
    ov = report["overall"]
    dims = ov["dimensions"]
    ar = ov["aspect_ratio"]
    fmts = ov["format_distribution"]
    modes = ov["color_mode_distribution"]
    q_flags = ov["quality_indicators"]["flagged_counts"]

    def _dim_pair(w, h) -> str:
        return f"{w} x {h}" if w is not None and h is not None else "N/A"

    lines = [
        "",
        "========== IMAGE QUALITY ANALYSIS ==========",
        "",
        f"TOTAL IMAGES: {ov['total_images']} (Unreadable: {ov['unreadable_images']})",
        "",
        "IMAGE DIMENSIONS:",
        f"Minimum: {_dim_pair(dims['min_width'], dims['min_height'])}",
        f"Maximum: {_dim_pair(dims['max_width'], dims['max_height'])}",
        f"Average: {_dim_pair(dims['avg_width'], dims['avg_height'])}",
        f"Unusually small (<{SMALL_DIM_THRESHOLD}px): {q_flags['unusually_small']}",
        "",
        "ASPECT RATIO:",
        f"Minimum: {ar['min'] if ar['min'] is not None else 'N/A'}",
        f"Maximum: {ar['max'] if ar['max'] is not None else 'N/A'}",
        f"Average: {ar['avg'] if ar['avg'] is not None else 'N/A'}",
        f"Unusual (<{MIN_ASPECT_RATIO} or >{MAX_ASPECT_RATIO}): {q_flags['unusual_aspect_ratio']}",
        "",
        "IMAGE FORMATS:",
        f"JPG: {fmts['JPG']}",
        f"JPEG: {fmts['JPEG']}",
        f"PNG: {fmts['PNG']}",
        f"BMP: {fmts['BMP']}",
        f"WEBP: {fmts['WEBP']}",
        "",
        "COLOR MODES:",
        f"RGB: {modes['RGB']}",
        f"RGBA: {modes['RGBA']}",
        f"Grayscale: {modes['Grayscale_L']}",
        f"Other: {modes['Palette_P'] + modes['Other']} (Palette P={modes['Palette_P']}, Other={modes['Other']})",
        "",
        "IMAGE QUALITY:",
        f"Potentially dark: {q_flags['potentially_dark']}",
        f"Potentially bright: {q_flags['potentially_bright']}",
        f"Low contrast: {q_flags['low_contrast']}",
        f"Potentially blurry: {q_flags['potentially_blurry']}",
        "",
        "FOLDER-WISE ANALYSIS:",
    ]

    for split in SPLITS:
        for category in CATEGORIES:
            key = f"{split}/{category}"
            label = f"{split.capitalize()}/{category.capitalize()}"
            fs = report["folders"][key]
            fd = fs["dimensions"]
            fq = fs["quality_indicators"]["flagged_counts"]
            lines.append(
                f"{label}: total={fs['total_images']}, "
                f"avg_dim={_dim_pair(fd['avg_width'], fd['avg_height'])}, "
                f"dark={fq['potentially_dark']}, bright={fq['potentially_bright']}, "
                f"low_contrast={fq['low_contrast']}, blurry={fq['potentially_blurry']}"
            )

    if report["missing_directories"]:
        lines.extend(["", f"Missing Directories: {', '.join(report['missing_directories'])}"])

    lines.extend([
        "",
        f"Quality backend used: {report['dependencies_used']['quality_backend']}",
        "========== ANALYSIS COMPLETE ==========",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze image dimensions, formats, modes, and quality (Step 3).")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR), help="Path to dataset/tyre")
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH), help="Output JSON report path")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    report_path = Path(args.report_path)

    print(f"[*] Analyzing dataset: {dataset_dir}", flush=True)
    try:
        report = analyze_image_quality(dataset_dir, verbose=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1

    print(format_terminal_report(report), flush=True)
    print(f"\nJSON report saved to: {report_path}", flush=True)
    return 1 if report["missing_directories"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
