"""Step 1: Dataset structure and image readability inspection (read-only).

Usage (from project root):
    python backend/training/inspect_dataset.py
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    from PIL import Image, UnidentifiedImageError
except ImportError:
    print(
        "[ERROR] Pillow (PIL) is required to inspect images but is not installed in this environment.",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset" / "tyre"

SPLITS = ("train", "val", "test")
CATEGORIES = ("good", "defective")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class FolderStats:
    split: str
    category: str
    exists: bool = True
    total: int = 0
    valid: int = 0
    corrupted: int = 0
    corrupted_files: list[tuple[str, str]] = field(default_factory=list)
    unsupported_files: list[str] = field(default_factory=list)


@dataclass
class InspectionReport:
    dataset_dir: Path
    folders: list[FolderStats] = field(default_factory=list)
    missing_directories: list[str] = field(default_factory=list)

    @property
    def total_images(self) -> int:
        return sum(f.total for f in self.folders)

    @property
    def valid_images(self) -> int:
        return sum(f.valid for f in self.folders)

    @property
    def corrupted_images(self) -> int:
        return sum(f.corrupted for f in self.folders)


def _check_image_readable(image_path: Path) -> tuple[bool, str | None]:
    """Open and fully decode an image with Pillow without modifying the file."""
    try:
        with Image.open(image_path) as img:
            img.load()
        return True, None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return False, str(exc) or exc.__class__.__name__
    except Exception as exc:  # pragma: no cover - defensive fallback
        return False, f"{exc.__class__.__name__}: {exc}"


def inspect_dataset(dataset_dir: Path) -> InspectionReport:
    """Inspect all six split/category folders under dataset_dir (read-only)."""
    report = InspectionReport(dataset_dir=dataset_dir)

    if not dataset_dir.exists() or not dataset_dir.is_dir():
        report.missing_directories.append(str(dataset_dir))
        for split in SPLITS:
            for category in CATEGORIES:
                folder = dataset_dir / split / category
                report.missing_directories.append(f"{split}/{category}")
                report.folders.append(FolderStats(split=split, category=category, exists=False))
        return report

    for split in SPLITS:
        for category in CATEGORIES:
            folder = dataset_dir / split / category
            stats = FolderStats(split=split, category=category)

            if not folder.exists() or not folder.is_dir():
                stats.exists = False
                report.missing_directories.append(f"{split}/{category}")
                report.folders.append(stats)
                continue

            try:
                entries = sorted(p for p in folder.iterdir() if p.is_file())
            except OSError as exc:
                stats.exists = False
                report.missing_directories.append(f"{split}/{category} (unreadable: {exc})")
                report.folders.append(stats)
                continue

            for file_path in entries:
                ext = file_path.suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    stats.unsupported_files.append(str(file_path))
                    continue

                stats.total += 1
                ok, reason = _check_image_readable(file_path)
                if ok:
                    stats.valid += 1
                else:
                    stats.corrupted += 1
                    stats.corrupted_files.append((str(file_path), reason or "unreadable"))

            report.folders.append(stats)

    return report


def format_report(report: InspectionReport) -> str:
    """Format the inspection report for terminal output."""
    lines: list[str] = ["", "========== DATASET INSPECTION ==========", ""]

    by_split: dict[str, list[FolderStats]] = {s: [] for s in SPLITS}
    for folder in report.folders:
        by_split[folder.split].append(folder)

    for split in SPLITS:
        lines.append(f"[{split.upper()}]")
        for folder in by_split[split]:
            lines.append(f"{folder.category}:")
            if not folder.exists:
                lines.append("  Status: MISSING DIRECTORY")
            lines.append(f"  Total: {folder.total}")
            lines.append(f"  Valid: {folder.valid}")
            lines.append(f"  Corrupted: {folder.corrupted}")
            lines.append("")

    missing_str = ", ".join(report.missing_directories) if report.missing_directories else "None"
    lines.extend([
        f"Total Images: {report.total_images}",
        f"Valid Images: {report.valid_images}",
        f"Corrupted Images: {report.corrupted_images}",
        f"Missing Directories: {missing_str}",
        "",
    ])

    corrupted_entries = [
        (f.split, f.category, path, reason)
        for f in report.folders
        for path, reason in f.corrupted_files
    ]
    if corrupted_entries:
        lines.append("Corrupted / Unreadable Files:")
        for split, category, path, reason in corrupted_entries:
            lines.append(f"  - [{split}/{category}] {path}: {reason}")
        lines.append("")

    unsupported_entries = [
        (f.split, f.category, path)
        for f in report.folders
        for path in f.unsupported_files
    ]
    if unsupported_entries:
        lines.append("Non-Image / Unsupported Files Ignored:")
        for split, category, path in unsupported_entries:
            lines.append(f"  - [{split}/{category}] {path}")
        lines.append("")

    lines.append("========== INSPECTION COMPLETE ==========")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect tyre dataset structure and image readability.")
    parser.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to the prepared tyre dataset root (default: dataset/tyre)",
    )
    args = parser.parse_args()

    try:
        report = inspect_dataset(Path(args.dataset_dir))
    except Exception as exc:
        print(f"[ERROR] Unexpected error during dataset inspection: {exc}", file=sys.stderr, flush=True)
        return 1

    print(format_report(report), flush=True)
    return 1 if report.missing_directories else 0


if __name__ == "__main__":
    raise SystemExit(main())
