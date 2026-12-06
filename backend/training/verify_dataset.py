"""Step 6: Final dataset verification and readiness assessment (read-only).

Usage (from project root):
    python backend/training/verify_dataset.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.detect_duplicates import detect_duplicates  # noqa: E402
from backend.training.inspect_dataset import (  # noqa: E402
    CATEGORIES,
    DEFAULT_DATASET_DIR,
    SPLITS,
    inspect_dataset,
)

DEFAULT_REPORTS_DIR = PROJECT_ROOT / "backend" / "training" / "reports"


def _load_json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def verify_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict:
    """Verify dataset structure, readability, duplicates, distribution, and prior reports."""
    quality_path = reports_dir / "image_quality_report.json"
    dist_path = reports_dir / "dataset_distribution_report.json"
    quality_report = _load_json_if_exists(quality_path)
    dist_report = _load_json_if_exists(dist_path)

    # Direct filesystem verification (never trust reports alone)
    inspection = inspect_dataset(dataset_dir)
    duplicates = detect_duplicates(dataset_dir)

    folder_counts: dict[str, int] = {}
    empty_folders: list[str] = []
    split_counts = {s: 0 for s in SPLITS}
    class_counts = {c: 0 for c in CATEGORIES}

    for folder in inspection.folders:
        key = f"{folder.split}/{folder.category}"
        folder_counts[key] = folder.valid
        split_counts[folder.split] += folder.valid
        class_counts[folder.category] += folder.valid
        if folder.exists and folder.valid == 0:
            empty_folders.append(key)

    critical_issues: list[str] = []
    unresolved_warnings: list[str] = []
    image_quality_warnings: list[str] = []
    distribution_warnings: list[str] = []
    recommendations: list[str] = []

    if inspection.missing_directories:
        critical_issues.append(f"Missing required directories: {', '.join(inspection.missing_directories)}")
    if empty_folders:
        critical_issues.append(f"Empty dataset folders (0 valid images): {', '.join(empty_folders)}")
    if inspection.valid_images == 0:
        critical_issues.append("Dataset contains zero valid images.")
    if inspection.corrupted_images > 0:
        critical_issues.append(f"{inspection.corrupted_images} corrupted or unreadable image(s) found.")
    if duplicates.cross_split_groups:
        critical_issues.append(
            f"{len(duplicates.cross_split_groups)} cross-split duplicate group(s) cause data leakage."
        )

    # Duplicate warnings (non-critical when within same split)
    if duplicates.within_folder_groups:
        unresolved_warnings.append(
            f"{len(duplicates.within_folder_groups)} within-folder exact duplicate group(s) present."
        )
        recommendations.append("Review within-folder duplicates to decide whether extra copies should be deduplicated before training.")
    if duplicates.cross_class_groups:
        critical_issues.append(
            f"{len(duplicates.cross_class_groups)} cross-class duplicate group(s) found (same image in both good and defective)."
        )

    # Check image quality report
    if quality_report is None:
        unresolved_warnings.append("Step 3 image_quality_report.json not found; run analyze_image_quality.py.")
    else:
        ov = quality_report.get("overall", {})
        dims = ov.get("dimensions", {})
        ar = ov.get("aspect_ratio", {})
        flags = ov.get("quality_indicators", {}).get("flagged_counts", {})
        blurry = flags.get("potentially_blurry", 0)
        low_contrast = flags.get("low_contrast", 0)
        dark = flags.get("potentially_dark", 0)
        bright = flags.get("potentially_bright", 0)
        small = flags.get("unusually_small", 0)
        unusual_ar = flags.get("unusual_aspect_ratio", 0)

        if blurry:
            image_quality_warnings.append(f"{blurry} potentially blurry image(s) flagged for visual review.")
        if low_contrast:
            image_quality_warnings.append(f"{low_contrast} low-contrast image(s) flagged for visual review.")
        if dark:
            image_quality_warnings.append(f"{dark} potentially dark image(s) flagged.")
        if bright:
            image_quality_warnings.append(f"{bright} potentially bright image(s) flagged.")
        if small:
            image_quality_warnings.append(f"{small} unusually small image(s) (<224px) flagged.")
        if unusual_ar:
            image_quality_warnings.append(f"{unusual_ar} unusual aspect ratio image(s) flagged.")

        if blurry or low_contrast:
            recommendations.append(
                "Inspect generated contact sheets under backend/training/reports/visual_reviews/ to confirm flagged blurry/low-contrast images are valid real-world samples."
            )
        if dims.get("min_width") and dims.get("max_width") and dims["min_width"] != dims["max_width"]:
            recommendations.append(
                f"Image sizes vary ({dims['min_width']}x{dims['min_height']} to {dims['max_width']}x{dims['max_height']}); configure consistent input resizing in the training pipeline."
            )
        if ar.get("avg"):
            recommendations.append(f"Average aspect ratio is {ar['avg']}.")

    # Check distribution report
    if dist_report is None:
        unresolved_warnings.append("Step 5 dataset_distribution_report.json not found; run analyze_dataset_distribution.py.")
    else:
        for w in dist_report.get("warnings", []):
            distribution_warnings.append(w)

    unresolved_warnings.extend(image_quality_warnings)
    unresolved_warnings.extend(distribution_warnings)

    if critical_issues:
        status = "NOT READY"
    elif unresolved_warnings:
        status = "READY WITH WARNINGS"
    else:
        status = "READY"

    extra_duplicate_count = sum(len(g.entries) - 1 for g in duplicates.groups)
    result = {
        "verification_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "readiness_status": status,
        "total_images": inspection.total_images,
        "valid_images": inspection.valid_images,
        "corrupted_images": inspection.corrupted_images,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "folder_counts": folder_counts,
        "duplicate_groups": len(duplicates.groups),
        "duplicate_extra_images": extra_duplicate_count,
        "cross_split_duplicates": len(duplicates.cross_split_groups),
        "cross_class_duplicates": len(duplicates.cross_class_groups),
        "missing_directories": inspection.missing_directories,
        "empty_folders": empty_folders,
        "critical_issues": critical_issues,
        "image_quality_warnings": image_quality_warnings,
        "distribution_warnings": distribution_warnings,
        "unresolved_warnings": unresolved_warnings,
        "recommendations": recommendations,
        "reports_checked": {
            "image_quality_report": str(quality_path) if quality_report is not None else None,
            "dataset_distribution_report": str(dist_path) if dist_report is not None else None,
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "final_dataset_verification.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Final dataset verification and readiness check (Step 6).")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR), help="Path to dataset/tyre")
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR), help="Reports directory")
    args = parser.parse_args()

    try:
        res = verify_dataset(Path(args.dataset_dir), Path(args.reports_dir))
    except Exception as exc:
        print(f"[ERROR] Verification failed: {exc}", file=sys.stderr, flush=True)
        return 1

    print("\n========== FINAL DATASET VERIFICATION ==========", flush=True)
    print(f"Readiness Status:       {res['readiness_status']}", flush=True)
    print(f"Total / Valid Images:   {res['total_images']} / {res['valid_images']}", flush=True)
    print(f"Corrupted Images:       {res['corrupted_images']}", flush=True)
    print(f"Splits (train/val/test): {res['split_counts']['train']} / {res['split_counts']['val']} / {res['split_counts']['test']}", flush=True)
    print(f"Classes (good/defective): {res['class_counts']['good']} / {res['class_counts']['defective']}", flush=True)
    print(f"Duplicate Groups:       {res['duplicate_groups']} ({res['duplicate_extra_images']} extra copies)", flush=True)
    print(f"Cross-Split Duplicates: {res['cross_split_duplicates']}", flush=True)
    print(f"Missing Directories:    {', '.join(res['missing_directories']) or 'None'}", flush=True)

    if res["critical_issues"]:
        print("\nCritical Issues:", flush=True)
        for item in res["critical_issues"]:
            print(f"  - {item}", flush=True)
    if res["unresolved_warnings"]:
        print("\nUnresolved Warnings:", flush=True)
        for item in res["unresolved_warnings"]:
            print(f"  - {item}", flush=True)
    if res["recommendations"]:
        print("\nRecommendations:", flush=True)
        for item in res["recommendations"]:
            print(f"  - {item}", flush=True)

    print(f"\nSaved Final Report:     {Path(args.reports_dir) / 'final_dataset_verification.json'}", flush=True)
    print("========== VERIFICATION COMPLETE ==========", flush=True)
    return 1 if res["readiness_status"] == "NOT READY" else 0


if __name__ == "__main__":
    raise SystemExit(main())
