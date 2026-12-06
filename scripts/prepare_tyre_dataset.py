"""CLI runner for preparing a classification dataset (Steps 1-4).

Usage (from project root):
    python scripts/prepare_tyre_dataset.py --source "/path/to/raw_dataset" --target "dataset/tyre"
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Settings  # noqa: E402
from backend.errors import AppError  # noqa: E402
from backend.services.tyre_dataset_prep import prepare_tyre_dataset  # noqa: E402


def main() -> int:
    default_source = os.getenv("TYRE_SOURCE_DIR")
    parser = argparse.ArgumentParser(description="Prepare classification dataset (Steps 1-4).")
    parser.add_argument(
        "--source",
        default=default_source,
        required=default_source is None,
        help="Path to raw dataset directory (or set TYRE_SOURCE_DIR)",
    )
    parser.add_argument("--target", default=str(PROJECT_ROOT / "dataset" / "tyre"), help="Target directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified split")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a target directory that already has prepared data",
    )
    args = parser.parse_args()

    source_dir = Path(args.source)
    target_root = Path(args.target)
    settings = Settings.from_env(PROJECT_ROOT)

    print(f"[*] Source dataset: {source_dir}", flush=True)
    print(f"[*] Target folder:  {target_root}", flush=True)

    try:
        report = prepare_tyre_dataset(
            source_dir,
            target_root,
            settings=settings,
            seed=args.seed,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError, OSError, AppError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1

    val = report["step3_validation"]
    spl = report["step4_split"]
    print("\n=== TyreNet Dataset Preparation Summary ===", flush=True)
    print(f"Total scanned:      {val['total_scanned']}", flush=True)
    print(f"Valid images:       {val['valid_images']} (good={val['good_images']}, defective={val['defective_images']})", flush=True)
    print(f"Excluded files:     {val['invalid_images']}", flush=True)
    print(f"Duplicate groups:   {val['exact_duplicate_groups']} exact, {val['near_duplicate_groups']} near-dup", flush=True)
    print(f"Leakage groups:     {spl['leaking_duplicate_groups']}", flush=True)
    print(f"Split CSV:          {spl['csv_path']}", flush=True)
    print(f"Report (Markdown):  {target_root / 'dataset_preparation_report.md'}", flush=True)
    print(f"Report (JSON):      {target_root / 'dataset_preparation_report.json'}", flush=True)
    print(f"Ready for training: {report['ready_for_training']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
