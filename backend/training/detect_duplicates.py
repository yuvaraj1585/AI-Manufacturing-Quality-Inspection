"""Step 2: Exact SHA-256 duplicate image detection across dataset/tyre (read-only).

Usage (from project root):
    python backend/training/detect_duplicates.py
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.inspect_dataset import (  # noqa: E402
    CATEGORIES,
    DEFAULT_DATASET_DIR,
    SPLITS,
    SUPPORTED_EXTENSIONS,
    _check_image_readable,
)

_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class ImageEntry:
    split: str
    category: str
    filename: str
    full_path: Path
    sha256: str

    @property
    def folder_key(self) -> str:
        return f"{self.split}/{self.category}"


@dataclass
class DuplicateGroup:
    sha256: str
    entries: list[ImageEntry]

    @property
    def folders(self) -> list[str]:
        return sorted({e.folder_key for e in self.entries})

    @property
    def splits(self) -> list[str]:
        return sorted({e.split for e in self.entries})

    @property
    def categories(self) -> list[str]:
        return sorted({e.category for e in self.entries})

    @property
    def is_within_folder(self) -> bool:
        return len(self.folders) == 1

    @property
    def is_cross_folder(self) -> bool:
        return len(self.folders) > 1

    @property
    def is_cross_split(self) -> bool:
        return len(self.splits) > 1

    @property
    def is_cross_class(self) -> bool:
        return len(self.categories) > 1


@dataclass
class DuplicateReport:
    dataset_dir: Path
    total_valid_images: int = 0
    unique_images: int = 0
    skipped_unreadable: int = 0
    missing_directories: list[str] = field(default_factory=list)
    groups: list[DuplicateGroup] = field(default_factory=list)

    @property
    def within_folder_groups(self) -> list[DuplicateGroup]:
        return [g for g in self.groups if g.is_within_folder]

    @property
    def cross_folder_groups(self) -> list[DuplicateGroup]:
        return [g for g in self.groups if g.is_cross_folder]

    @property
    def cross_split_groups(self) -> list[DuplicateGroup]:
        return [g for g in self.groups if g.is_cross_split]

    @property
    def cross_class_groups(self) -> list[DuplicateGroup]:
        return [g for g in self.groups if g.is_cross_class]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def detect_duplicates(dataset_dir: Path) -> DuplicateReport:
    """Scan all six folders and detect exact SHA-256 duplicates without modifying files."""
    report = DuplicateReport(dataset_dir=dataset_dir)
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        report.missing_directories.append(str(dataset_dir))
        return report

    by_hash: dict[str, list[ImageEntry]] = defaultdict(list)

    for split in SPLITS:
        for category in CATEGORIES:
            folder = dataset_dir / split / category
            if not folder.exists() or not folder.is_dir():
                report.missing_directories.append(f"{split}/{category}")
                continue

            for file_path in sorted(p for p in folder.iterdir() if p.is_file()):
                if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                ok, _ = _check_image_readable(file_path)
                if not ok:
                    report.skipped_unreadable += 1
                    continue

                sha = _sha256_file(file_path)
                report.total_valid_images += 1
                by_hash[sha].append(
                    ImageEntry(
                        split=split,
                        category=category,
                        filename=file_path.name,
                        full_path=file_path.resolve(),
                        sha256=sha,
                    )
                )

    report.unique_images = len(by_hash)
    report.groups = [
        DuplicateGroup(sha256=sha, entries=entries)
        for sha, entries in sorted(by_hash.items(), key=lambda kv: (kv[1][0].split, kv[1][0].category, kv[1][0].filename))
        if len(entries) > 1
    ]
    return report


def _format_group_list(title: str, groups: list[DuplicateGroup]) -> list[str]:
    lines = [f"--- {title} ({len(groups)} group(s)) ---"]
    if not groups:
        lines.append("  None")
        lines.append("")
        return lines

    for idx, grp in enumerate(groups, start=1):
        flags = []
        if grp.is_within_folder:
            flags.append(f"within {grp.folders[0]}")
        else:
            flags.append(f"folders={', '.join(grp.folders)}")
        if grp.is_cross_split:
            flags.append(f"CROSS-SPLIT ({', '.join(grp.splits)})")
        if grp.is_cross_class:
            flags.append(f"CROSS-CLASS ({', '.join(grp.categories)})")

        lines.append(f"  Group {idx} [sha256: {grp.sha256[:16]}...] ({len(grp.entries)} copies | {' | '.join(flags)})")
        for entry in grp.entries:
            lines.append(f"    - [{entry.folder_key}] {entry.filename} -> {entry.full_path}")
    lines.append("")
    return lines


def format_report(report: DuplicateReport) -> str:
    lines: list[str] = ["", "========== DUPLICATE IMAGE DETECTION (SHA-256) ==========", ""]
    lines.append(f"Dataset Directory:       {report.dataset_dir}")
    lines.append(f"Total Valid Images:      {report.total_valid_images}")
    lines.append(f"Unique Images (SHA-256): {report.unique_images}")
    lines.append(f"Total Duplicate Groups:  {len(report.groups)}")
    lines.append(f"  Within-folder groups:  {len(report.within_folder_groups)}")
    lines.append(f"  Cross-folder groups:   {len(report.cross_folder_groups)}")
    lines.append(f"  Cross-split groups:    {len(report.cross_split_groups)}")
    lines.append(f"  Cross-class groups:    {len(report.cross_class_groups)}")
    lines.append(f"Skipped Unreadable:      {report.skipped_unreadable}")
    missing_str = ", ".join(report.missing_directories) if report.missing_directories else "None"
    lines.append(f"Missing Directories:     {missing_str}")
    lines.append("")

    lines.extend(_format_group_list("Within-Folder Duplicates", report.within_folder_groups))
    lines.extend(_format_group_list("Cross-Folder Duplicates", report.cross_folder_groups))
    lines.extend(_format_group_list("Cross-Split Duplicates (train/val/test)", report.cross_split_groups))
    lines.extend(_format_group_list("Cross-Class Duplicates (good/defective)", report.cross_class_groups))

    lines.append("========== DUPLICATE DETECTION COMPLETE ==========")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect exact SHA-256 duplicate images in dataset/tyre.")
    parser.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to the prepared tyre dataset root (default: dataset/tyre)",
    )
    args = parser.parse_args()

    try:
        report = detect_duplicates(Path(args.dataset_dir))
    except Exception as exc:
        print(f"[ERROR] Unexpected error during duplicate detection: {exc}", file=sys.stderr, flush=True)
        return 1

    print(format_report(report), flush=True)
    return 1 if report.missing_directories else 0


if __name__ == "__main__":
    raise SystemExit(main())
