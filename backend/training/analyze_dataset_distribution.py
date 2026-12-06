"""Step 5: Dataset class and split distribution analysis + charts (read-only).

Usage (from project root):
    python backend/training/analyze_dataset_distribution.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None  # type: ignore

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.detect_duplicates import detect_duplicates  # noqa: E402
from backend.training.inspect_dataset import (  # noqa: E402
    CATEGORIES,
    DEFAULT_DATASET_DIR,
    SPLITS,
    SUPPORTED_EXTENSIONS,
)

DEFAULT_REPORTS_DIR = PROJECT_ROOT / "backend" / "training" / "reports"
DRIFT_WARNING_THRESHOLD_PCT = 5.0


def _draw_pillow_bar_chart(title: str, labels: list[str], values: list[int], out_path: Path) -> None:
    if Image is None:
        return
    width, height = 640, 380
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((20, 16), title, fill=(15, 23, 42), font=font)

    max_val = max(values) if values and max(values) > 0 else 1
    chart_top, chart_bottom = 60, 320
    chart_h = chart_bottom - chart_top
    bar_area_w = (width - 80) // max(len(labels), 1)
    bar_w = max(30, min(90, bar_area_w - 24))

    colors = [(37, 99, 235), (220, 38, 38), (16, 185, 129), (245, 158, 11)]
    for i, (label, val) in enumerate(zip(labels, values)):
        cx = 40 + i * bar_area_w + bar_area_w // 2
        bh = int((val / max_val) * chart_h)
        x0, x1 = cx - bar_w // 2, cx + bar_w // 2
        y0, y1 = chart_bottom - bh, chart_bottom
        draw.rectangle([x0, y0, x1, y1], fill=colors[i % len(colors)])
        draw.text((x0, y0 - 16), str(val), fill=(15, 23, 42), font=font)
        draw.text((x0, chart_bottom + 10), label, fill=(51, 65, 85), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def _generate_charts(
    class_counts: dict[str, int],
    split_counts: dict[str, int],
    per_split_counts: dict[str, dict[str, int]],
    reports_dir: Path,
) -> dict[str, str]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    p1 = reports_dir / "dist_good_vs_defective.png"
    p2 = reports_dir / "dist_train_val_test.png"
    p3 = reports_dir / "dist_class_by_split.png"

    if plt is not None:
        # 1. Good vs Defective
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["good", "defective"], [class_counts["good"], class_counts["defective"]], color=["#16a34a", "#dc2626"])
        ax.set_title("Class Distribution: Good vs Defective")
        ax.set_ylabel("Image Count")
        for idx, val in enumerate([class_counts["good"], class_counts["defective"]]):
            ax.text(idx, val, str(val), ha="center", va="bottom")
        fig.tight_layout()
        fig.savefig(p1, dpi=140)
        plt.close(fig)

        # 2. Train / Val / Test
        fig, ax = plt.subplots(figsize=(6, 4))
        s_vals = [split_counts[s] for s in SPLITS]
        ax.bar(list(SPLITS), s_vals, color=["#2563eb", "#7c3aed", "#0891b2"])
        ax.set_title("Dataset Split Distribution (Train / Val / Test)")
        ax.set_ylabel("Image Count")
        for idx, val in enumerate(s_vals):
            ax.text(idx, val, str(val), ha="center", va="bottom")
        fig.tight_layout()
        fig.savefig(p2, dpi=140)
        plt.close(fig)

        # 3. Class distribution within each split
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = list(range(len(SPLITS)))
        w = 0.35
        g_vals = [per_split_counts[s]["good"] for s in SPLITS]
        d_vals = [per_split_counts[s]["defective"] for s in SPLITS]
        ax.bar([i - w / 2 for i in x], g_vals, width=w, label="good", color="#16a34a")
        ax.bar([i + w / 2 for i in x], d_vals, width=w, label="defective", color="#dc2626")
        ax.set_xticks(x)
        ax.set_xticklabels(list(SPLITS))
        ax.set_title("Class Distribution Within Each Split")
        ax.set_ylabel("Image Count")
        ax.legend()
        fig.tight_layout()
        fig.savefig(p3, dpi=140)
        plt.close(fig)
    else:
        _draw_pillow_bar_chart("Good vs Defective", ["good", "defective"], [class_counts["good"], class_counts["defective"]], p1)
        _draw_pillow_bar_chart("Train / Val / Test", list(SPLITS), [split_counts[s] for s in SPLITS], p2)
        _draw_pillow_bar_chart(
            "Class by Split",
            [f"{s}:{c}" for s in SPLITS for c in CATEGORIES],
            [per_split_counts[s][c] for s in SPLITS for c in CATEGORIES],
            p3,
        )

    return {
        "good_vs_defective": str(p1),
        "train_val_test": str(p2),
        "class_by_split": str(p3),
    }


def analyze_dataset_distribution(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict:
    """Analyze class balance and train/val/test proportions directly from disk."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    folder_counts: dict[str, int] = {}
    per_split_counts: dict[str, dict[str, int]] = {s: {c: 0 for c in CATEGORIES} for s in SPLITS}
    missing_directories: list[str] = []
    empty_directories: list[str] = []

    for split in SPLITS:
        for category in CATEGORIES:
            key = f"{split}/{category}"
            folder = dataset_dir / split / category
            if not folder.exists() or not folder.is_dir():
                missing_directories.append(key)
                folder_counts[key] = 0
                continue
            count = sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
            folder_counts[key] = count
            per_split_counts[split][category] = count
            if count == 0:
                empty_directories.append(key)

    class_counts = {c: sum(per_split_counts[s][c] for s in SPLITS) for c in CATEGORIES}
    split_counts = {s: sum(per_split_counts[s][c] for c in CATEGORIES) for s in SPLITS}
    total_images = sum(split_counts.values())

    class_percentages = {
        c: round((class_counts[c] / total_images) * 100, 2) if total_images else 0.0
        for c in CATEGORIES
    }
    split_percentages = {
        s: round((split_counts[s] / total_images) * 100, 2) if total_images else 0.0
        for s in SPLITS
    }

    min_cls = min(class_counts.values())
    max_cls = max(class_counts.values())
    imbalance_ratio = round(max_cls / min_cls, 3) if min_cls > 0 else None

    per_split_pct: dict[str, dict[str, float]] = {}
    max_drift_pct = 0.0
    for s in SPLITS:
        st = split_counts[s]
        per_split_pct[s] = {
            c: round((per_split_counts[s][c] / st) * 100, 2) if st else 0.0
            for c in CATEGORIES
        }
        if st > 0 and total_images > 0:
            for c in CATEGORIES:
                drift = abs(per_split_pct[s][c] - class_percentages[c])
                max_drift_pct = max(max_drift_pct, drift)

    warnings: list[str] = []
    observations: list[str] = []

    if missing_directories:
        warnings.append(f"Missing directories: {', '.join(missing_directories)}")
    if empty_directories:
        warnings.append(f"Empty directories: {', '.join(empty_directories)}")
    if max_drift_pct > DRIFT_WARNING_THRESHOLD_PCT:
        warnings.append(
            f"Class distribution varies by up to {max_drift_pct:.2f}% across splits "
            f"(threshold {DRIFT_WARNING_THRESHOLD_PCT}%)."
        )
    else:
        observations.append(
            f"Class proportions are consistent across train/val/test (max drift: {max_drift_pct:.2f}%)."
        )

    if imbalance_ratio is not None:
        if imbalance_ratio > 1.5:
            warnings.append(f"Notable class imbalance detected (ratio {imbalance_ratio}:1).")
        else:
            observations.append(f"Classes are well balanced (imbalance ratio {imbalance_ratio}:1).")

    dup_report = detect_duplicates(dataset_dir)
    duplicate_summary = {
        "total_duplicate_groups": len(dup_report.groups),
        "within_folder_groups": len(dup_report.within_folder_groups),
        "cross_folder_groups": len(dup_report.cross_folder_groups),
        "cross_split_groups": len(dup_report.cross_split_groups),
        "cross_class_groups": len(dup_report.cross_class_groups),
    }
    if dup_report.cross_split_groups:
        warnings.append(f"{len(dup_report.cross_split_groups)} cross-split duplicate group(s) detected.")

    charts = _generate_charts(class_counts, split_counts, per_split_counts, reports_dir)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "total_images": total_images,
        "folder_counts": folder_counts,
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "split_counts": split_counts,
        "split_percentages": split_percentages,
        "class_imbalance_ratio": imbalance_ratio,
        "per_split_class_counts": per_split_counts,
        "per_split_class_percentages": per_split_pct,
        "distribution_consistency": {
            "max_class_drift_pct": round(max_drift_pct, 2),
            "is_consistent": max_drift_pct <= DRIFT_WARNING_THRESHOLD_PCT and not empty_directories,
        },
        "missing_directories": missing_directories,
        "empty_directories": empty_directories,
        "duplicate_summary": duplicate_summary,
        "warnings": warnings,
        "observations": observations,
        "charts": charts,
        "chart_backend": "matplotlib" if plt is not None else "pillow",
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_json = reports_dir / "dataset_distribution_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze dataset class and split distribution (Step 5).")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR), help="Path to dataset/tyre")
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR), help="Directory for reports and charts")
    args = parser.parse_args()

    try:
        report = analyze_dataset_distribution(Path(args.dataset_dir), Path(args.reports_dir))
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1

    print("\n========== DATASET DISTRIBUTION ANALYSIS ==========", flush=True)
    print(f"Total Images:          {report['total_images']}", flush=True)
    print(
        f"Classes:               good={report['class_counts']['good']} ({report['class_percentages']['good']}%), "
        f"defective={report['class_counts']['defective']} ({report['class_percentages']['defective']}%)",
        flush=True,
    )
    print(f"Class Imbalance Ratio: {report['class_imbalance_ratio']}:1", flush=True)
    for s in SPLITS:
        sc = report["per_split_class_counts"][s]
        sp = report["per_split_class_percentages"][s]
        print(
            f"  {s.upper():5s}: {report['split_counts'][s]:4d} ({report['split_percentages'][s]:5.2f}%) "
            f"[good={sc['good']} ({sp['good']}%), defective={sc['defective']} ({sp['defective']}%)]",
            flush=True,
        )
    print(f"Max Split Drift:       {report['distribution_consistency']['max_class_drift_pct']}%", flush=True)
    if report["warnings"]:
        print("Warnings:", flush=True)
        for w in report["warnings"]:
            print(f"  - {w}", flush=True)
    print(f"JSON Report:           {Path(args.reports_dir) / 'dataset_distribution_report.json'}", flush=True)
    print("========== DISTRIBUTION ANALYSIS COMPLETE ==========", flush=True)
    return 1 if report["missing_directories"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
