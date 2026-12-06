"""TyreNet dataset inspection, organization, validation, and stratified splitting (Steps 1-4)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import shutil
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import Image

from backend.config import ALLOWED_EXTENSIONS, Settings
from backend.errors import AppError
from backend.services.image_validation import validate_image

CATEGORIES = ("good", "defective")
SPLITS = ("train", "val", "test")
ANNOTATION_EXTENSIONS = {".txt", ".xml", ".json", ".csv", ".yaml", ".yml"}
SPLIT_RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}

ProgressFn = Callable[[str], None]


@dataclass(frozen=True)
class ImageRecord:
    source_path: str
    organized_path: str
    filename: str
    label: str
    format: str
    width: int
    height: int
    file_size: int
    sha256: str
    dhash: str


@dataclass(frozen=True)
class ExcludedFile:
    source_path: str
    filename: str
    label: str
    reason: str


class _UnionFind:
    def __init__(self, items: list[int]):
        self.parent = {i: i for i in items}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _default_progress(message: str) -> None:
    print(message, flush=True)


def _compute_dhash(data: bytes, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    with Image.open(io.BytesIO(data)) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    bits = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def _locate_category_dirs(source_dir: Path, max_depth: int = 3) -> dict[str, Path]:
    """Locate 'good' and 'defective' directories up to max_depth levels deep (case-insensitive)."""
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {source_dir}")

    found: dict[str, Path] = {}
    queue: deque[tuple[Path, int]] = deque([(source_dir, 0)])
    while queue and len(found) < len(CATEGORIES):
        current, depth = queue.popleft()
        try:
            children = sorted(p for p in current.iterdir() if p.is_dir())
        except OSError as exc:
            raise OSError(f"Cannot read directory '{current}': {exc}") from exc

        for child in children:
            key = child.name.strip().lower()
            if key in CATEGORIES and key not in found:
                found[key] = child
            elif depth + 1 < max_depth:
                queue.append((child, depth + 1))
    return found


def _iter_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file())


def _safe_copy_path(dest_dir: Path, filename: str, content_sha256: str) -> tuple[Path, bool]:
    """Return a non-overwriting destination path; skip copy if identical content already exists."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate, True

    existing_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if existing_hash == content_sha256:
        return candidate, False

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    idx = 1
    while True:
        alt = dest_dir / f"{stem}_{idx}{suffix}"
        if not alt.exists():
            return alt, True
        if hashlib.sha256(alt.read_bytes()).hexdigest() == content_sha256:
            return alt, False
        idx += 1


def has_existing_prepared_data(target_root: Path) -> bool:
    """Return True if target_root already contains split files or prepared outputs."""
    if (target_root / "splits.csv").exists():
        return True
    for stage in ("original", *SPLITS):
        for cat in CATEGORIES:
            d = target_root / stage / cat
            if d.is_dir() and any(d.iterdir()):
                return True
    return False


# ---------------------------------------------------------------------------
# Step 1: Fast read-only inspection
# ---------------------------------------------------------------------------

def inspect_source_dataset(
    source_dir: Path,
    settings: Settings | None = None,
    deep_validate: bool = True,
) -> dict:
    """Inspect the raw TyreNet dataset without modifying or deleting any source files."""
    settings = settings or Settings.from_env()
    category_dirs = _locate_category_dirs(source_dir)
    missing_categories = [c for c in CATEGORIES if c not in category_dirs]

    annotation_files: list[str] = []
    for p in _iter_files(source_dir):
        if p.suffix.lower() in ANNOTATION_EXTENSIONS:
            annotation_files.append(str(p.relative_to(source_dir)))

    category_counts: dict[str, int] = {}
    files_by_category: dict[str, list[Path]] = {}
    format_counts: Counter[str] = Counter()
    corrupted_or_unreadable: list[dict] = []
    seen_hashes: dict[str, str] = {}
    exact_duplicates: list[dict] = []
    total_files = 0

    for cat in CATEGORIES:
        cat_dir = category_dirs.get(cat)
        if not cat_dir:
            category_counts[cat] = 0
            files_by_category[cat] = []
            continue
        files = _iter_files(cat_dir)
        category_counts[cat] = len(files)
        files_by_category[cat] = files
        total_files += len(files)

        if not deep_validate:
            for file_path in files:
                ext = file_path.suffix.lower()
                if ext in ALLOWED_EXTENSIONS:
                    format_counts[ext.lstrip(".").upper()] += 1
            continue

        for file_path in files:
            ext = file_path.suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                corrupted_or_unreadable.append({
                    "file": str(file_path),
                    "category": cat,
                    "reason": f"Unsupported file extension '{ext or '(none)'}'",
                })
                continue
            try:
                data = file_path.read_bytes()
                validated = validate_image(data, file_path.name, settings)
            except (OSError, AppError) as exc:
                corrupted_or_unreadable.append({
                    "file": str(file_path),
                    "category": cat,
                    "reason": getattr(exc, "message", str(exc)),
                })
                continue

            format_counts[validated.format] += 1
            if validated.sha256 in seen_hashes:
                exact_duplicates.append({
                    "file": str(file_path),
                    "category": cat,
                    "duplicate_of": seen_hashes[validated.sha256],
                    "sha256": validated.sha256,
                })
            else:
                seen_hashes[validated.sha256] = str(file_path)

    return {
        "source_dir": str(source_dir),
        "category_dirs": {k: str(v) for k, v in category_dirs.items()},
        "missing_categories": missing_categories,
        "total_files_scanned": total_files,
        "raw_counts_by_category": category_counts,
        "supported_formats_found": dict(sorted(format_counts.items())),
        "corrupted_or_unreadable_count": len(corrupted_or_unreadable),
        "corrupted_or_unreadable": corrupted_or_unreadable,
        "exact_duplicate_count": len(exact_duplicates),
        "exact_duplicates": exact_duplicates,
        "annotation_files_found": annotation_files,
        "has_annotations": len(annotation_files) > 0,
        "_files_by_category": files_by_category,
    }


# ---------------------------------------------------------------------------
# Step 2 & Step 3: Organize and Validate (single-pass decode)
# ---------------------------------------------------------------------------

def ensure_directory_structure(target_root: Path) -> None:
    """Create dataset/tyre/{original,train,val,test}/{good,defective}."""
    for stage in ("original", *SPLITS):
        for cat in CATEGORIES:
            (target_root / stage / cat).mkdir(parents=True, exist_ok=True)


def organize_and_validate(
    source_dir: Path,
    target_root: Path,
    settings: Settings | None = None,
    files_by_category: dict[str, list[Path]] | None = None,
    progress: ProgressFn = _default_progress,
) -> tuple[list[ImageRecord], list[ExcludedFile], dict]:
    """Copy valid images into original/{good,defective} and validate all files in one pass."""
    settings = settings or Settings.from_env()
    ensure_directory_structure(target_root)

    if files_by_category is None:
        category_dirs = _locate_category_dirs(source_dir)
        missing_categories = [c for c in CATEGORIES if c not in category_dirs]
        files_by_category = {
            cat: _iter_files(category_dirs[cat]) if cat in category_dirs else []
            for cat in CATEGORIES
        }
    else:
        missing_categories = [c for c in CATEGORIES if not files_by_category.get(c)]

    total_files = sum(len(files_by_category.get(c, [])) for c in CATEGORIES)
    if total_files == 0:
        raise ValueError(f"No files found in 'good' or 'defective' folders under: {source_dir}")

    valid_records: list[ImageRecord] = []
    excluded: list[ExcludedFile] = []
    processed = 0
    step_interval = max(1, min(100, total_files // 10 or 1))

    for cat in CATEGORIES:
        for file_path in files_by_category.get(cat, []):
            processed += 1
            ext = file_path.suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                excluded.append(
                    ExcludedFile(
                        source_path=str(file_path),
                        filename=file_path.name,
                        label=cat,
                        reason=f"Unsupported extension '{ext or '(none)'}' (allowed: JPG, JPEG, PNG, WEBP)",
                    )
                )
            else:
                try:
                    data = file_path.read_bytes()
                    validated = validate_image(data, file_path.name, settings)
                    dhash = _compute_dhash(data)
                    dest_path, should_copy = _safe_copy_path(
                        target_root / "original" / cat, file_path.name, validated.sha256
                    )
                    if should_copy:
                        shutil.copy2(file_path, dest_path)

                    valid_records.append(
                        ImageRecord(
                            source_path=str(file_path),
                            organized_path=str(dest_path),
                            filename=dest_path.name,
                            label=cat,
                            format=validated.format,
                            width=validated.width,
                            height=validated.height,
                            file_size=validated.size,
                            sha256=validated.sha256,
                            dhash=dhash,
                        )
                    )
                except (OSError, AppError) as exc:
                    excluded.append(
                        ExcludedFile(
                            source_path=str(file_path),
                            filename=file_path.name,
                            label=cat,
                            reason=getattr(exc, "message", str(exc)),
                        )
                    )

            if processed % step_interval == 0 or processed == total_files:
                progress(
                    f"  Validated & organized: {processed}/{total_files} "
                    f"(valid={len(valid_records)}, excluded={len(excluded)})"
                )

    sha_counts = Counter(r.sha256 for r in valid_records)
    dhash_counts = Counter(r.dhash for r in valid_records)
    exact_dup_groups = sum(1 for c in sha_counts.values() if c > 1)
    exact_dup_extra_images = sum(c - 1 for c in sha_counts.values() if c > 1)
    near_dup_groups = sum(1 for c in dhash_counts.values() if c > 1)

    widths = [r.width for r in valid_records]
    heights = [r.height for r in valid_records]
    resolutions = Counter(f"{r.width}x{r.height}" for r in valid_records)

    validation_summary = {
        "total_scanned": len(valid_records) + len(excluded),
        "valid_images": len(valid_records),
        "invalid_images": len(excluded),
        "good_images": sum(1 for r in valid_records if r.label == "good"),
        "defective_images": sum(1 for r in valid_records if r.label == "defective"),
        "missing_categories": missing_categories,
        "exact_duplicate_groups": exact_dup_groups,
        "exact_duplicate_extra_images": exact_dup_extra_images,
        "near_duplicate_groups": near_dup_groups,
        "formats": dict(Counter(r.format for r in valid_records)),
        "dimensions": {
            "min_width": min(widths) if widths else None,
            "max_width": max(widths) if widths else None,
            "avg_width": round(sum(widths) / len(widths), 1) if widths else None,
            "min_height": min(heights) if heights else None,
            "max_height": max(heights) if heights else None,
            "avg_height": round(sum(heights) / len(heights), 1) if heights else None,
            "top_resolutions": [{"resolution": k, "count": v} for k, v in resolutions.most_common(10)],
        },
        "excluded_files": [asdict(e) for e in excluded],
    }
    return valid_records, excluded, validation_summary


# ---------------------------------------------------------------------------
# Step 4: Stratified, Leakage-Safe Split (70 / 20 / 10, seed=42)
# ---------------------------------------------------------------------------

def _group_records(records: list[ImageRecord]) -> list[tuple[int, list[int]]]:
    """Group indices by exact sha256 and perceptual dHash so duplicates stay in one split."""
    indices = list(range(len(records)))
    uf = _UnionFind(indices)
    first_sha: dict[str, int] = {}
    first_dhash: dict[str, int] = {}

    for idx, rec in enumerate(records):
        uf.union(first_sha.setdefault(rec.sha256, idx), idx)
        uf.union(first_dhash.setdefault(rec.dhash, idx), idx)

    groups: dict[int, list[int]] = {}
    for idx in indices:
        groups.setdefault(uf.find(idx), []).append(idx)
    return sorted((gid, sorted(members)) for gid, members in groups.items())


def _assign_groups_to_splits(
    groups: list[tuple[int, list[int]]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[tuple[int, list[int]]]]:
    total = sum(len(m) for _, m in groups)
    targets = {s: ratios[s] * total for s in SPLITS}
    counts = {s: 0 for s in SPLITS}
    assigned: dict[str, list[tuple[int, list[int]]]] = {s: [] for s in SPLITS}

    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda item: len(item[1]), reverse=True)

    for item in ordered:
        best_split = max(SPLITS, key=lambda s: (targets[s] - counts[s], -SPLITS.index(s)))
        assigned[best_split].append(item)
        counts[best_split] += len(item[1])
    return assigned


def split_and_export(
    records: list[ImageRecord],
    target_root: Path,
    seed: int = 42,
    ratios: dict[str, float] | None = None,
    progress: ProgressFn = _default_progress,
) -> dict:
    """Perform stratified leakage-safe 70/20/10 split, copy files, and write splits.csv."""
    if not records:
        raise ValueError("Cannot split dataset: zero valid images remain after validation.")

    ratios = ratios or SPLIT_RATIOS
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    all_groups = _group_records(records)
    by_majority_label: dict[str, list[tuple[int, list[int]]]] = {c: [] for c in CATEGORIES}
    for gid, members in all_groups:
        label_counts = Counter(records[i].label for i in members)
        majority_label = label_counts.most_common(1)[0][0]
        by_majority_label[majority_label].append((gid, members))

    split_rows: list[dict] = []
    split_counts: dict[str, dict[str, int]] = {s: {c: 0 for c in CATEGORIES} for s in SPLITS}
    group_splits: dict[int, set[str]] = {}

    total_to_copy = len(records)
    copied = 0
    step_interval = max(1, min(100, total_to_copy // 5 or 1))

    for cat in CATEGORIES:
        cat_groups = by_majority_label[cat]
        assigned = _assign_groups_to_splits(cat_groups, ratios, seed=seed)
        for split_name in SPLITS:
            for gid, members in assigned[split_name]:
                group_splits.setdefault(gid, set()).add(split_name)
                for idx in members:
                    rec = records[idx]
                    dest_path, should_copy = _safe_copy_path(
                        target_root / split_name / rec.label, rec.filename, rec.sha256
                    )
                    if should_copy:
                        shutil.copy2(rec.organized_path, dest_path)

                    copied += 1
                    if copied % step_interval == 0 or copied == total_to_copy:
                        progress(f"  Copied to splits: {copied}/{total_to_copy}")

                    split_counts[split_name][rec.label] += 1
                    split_rows.append({
                        "filename": dest_path.name,
                        "relative_path": str(dest_path.relative_to(target_root)).replace("\\", "/"),
                        "label": rec.label,
                        "split": split_name,
                        "width": rec.width,
                        "height": rec.height,
                        "format": rec.format,
                        "sha256": rec.sha256,
                        "dhash": rec.dhash,
                        "group_id": gid,
                    })

    split_rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["label"], r["filename"]))

    csv_path = target_root / "splits.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filename", "relative_path", "label", "split", "width", "height", "format", "sha256", "dhash", "group_id"],
        )
        writer.writeheader()
        writer.writerows(split_rows)

    leaking_groups = sum(1 for splits_set in group_splits.values() if len(splits_set) > 1)
    both_classes_per_split = {
        s: (split_counts[s]["good"] > 0 and split_counts[s]["defective"] > 0) for s in SPLITS
    }

    return {
        "seed": seed,
        "ratios": ratios,
        "csv_path": str(csv_path),
        "total_split_images": len(split_rows),
        "split_counts": {
            s: {
                "good": split_counts[s]["good"],
                "defective": split_counts[s]["defective"],
                "total": split_counts[s]["good"] + split_counts[s]["defective"],
            }
            for s in SPLITS
        },
        "leaking_duplicate_groups": leaking_groups,
        "both_classes_present_in_all_splits": all(both_classes_per_split.values()),
        "both_classes_per_split": both_classes_per_split,
    }


def _render_markdown_report(report: dict) -> str:
    ins = report["step1_inspection"]
    val = report["step3_validation"]
    spl = report["step4_split"]
    dims = val["dimensions"]

    lines = [
        "# TyreNet Dataset Preparation Report",
        "",
        f"- **Generated at (UTC):** {report['generated_at']}",
        f"- **Source dataset:** `{ins['source_dir']}`",
        f"- **Prepared dataset root:** `{report['target_root']}`",
        f"- **Random seed:** `{spl['seed']}`",
        "- **Split ratios:** 70% train / 20% val / 10% test",
        "",
        "## 1. Dataset Summary",
        "",
        f"- Total files scanned: **{val['total_scanned']}**",
        f"- Valid images: **{val['valid_images']}**",
        f"- Invalid / excluded images: **{val['invalid_images']}**",
        f"- Exact duplicate groups: **{val['exact_duplicate_groups']}** ({val['exact_duplicate_extra_images']} extra copies)",
        f"- Near-duplicate groups (dHash): **{val['near_duplicate_groups']}**",
        f"- Annotation files in source: **{'Yes (' + str(len(ins['annotation_files_found'])) + ')' if ins['has_annotations'] else 'None'}**",
        f"- Image formats: `{val['formats']}`",
        f"- Dimensions (W×H): min `{dims['min_width']}×{dims['min_height']}`, max `{dims['max_width']}×{dims['max_height']}`, avg `{dims['avg_width']}×{dims['avg_height']}`",
        "",
        "## 2. Class Distribution",
        "",
        "| Class | Valid Images | Share |",
        "|---|---:|---:|",
    ]
    total_valid = max(val["valid_images"], 1)
    for cat in CATEGORIES:
        cnt = val[f"{cat}_images"]
        lines.append(f"| `{cat}` | {cnt} | {cnt / total_valid * 100:.1f}% |")

    lines.extend([
        "",
        "## 3. Train / Validation / Test Counts",
        "",
        "| Split | Good | Defective | Total | Share |",
        "|---|---:|---:|---:|---:|",
    ])
    total_split = max(spl["total_split_images"], 1)
    for s in SPLITS:
        sc = spl["split_counts"][s]
        lines.append(f"| `{s}` | {sc['good']} | {sc['defective']} | {sc['total']} | {sc['total'] / total_split * 100:.1f}% |")

    lines.extend([
        "",
        "## 4. Invalid & Duplicate Report",
        "",
        f"- Excluded files: **{val['invalid_images']}**",
        f"- Cross-split duplicate leakage groups: **{spl['leaking_duplicate_groups']}**",
        "",
    ])
    if val["excluded_files"]:
        lines.append("| File | Category | Reason |")
        lines.append("|---|---|---|")
        for item in val["excluded_files"]:
            lines.append(f"| `{item['filename']}` | `{item['label']}` | {item['reason']} |")
    else:
        lines.append("No invalid or corrupted files were found.")

    lines.extend([
        "",
        "## 5. Directory Structure & Split CSV",
        "",
        "```text",
        "dataset/tyre/",
        "├── original/{good,defective}/",
        "├── train/{good,defective}/",
        "├── val/{good,defective}/",
        "├── test/{good,defective}/",
        "├── splits.csv",
        "├── dataset_preparation_report.json",
        "└── dataset_preparation_report.md",
        "```",
        "",
        f"- **Split CSV:** `{spl['csv_path']}`",
        f"- **Ready for model training:** **{'YES' if report['ready_for_training'] else 'NO — review warnings'}**",
    ])
    return "\n".join(lines) + "\n"


def prepare_tyre_dataset(
    source_dir: Path,
    target_root: Path,
    settings: Settings | None = None,
    seed: int = 42,
    overwrite: bool = False,
    progress: ProgressFn = _default_progress,
) -> dict:
    """Run Steps 1-4 end-to-end with progress reporting and write JSON + Markdown reports."""
    settings = settings or Settings.from_env()

    if has_existing_prepared_data(target_root) and not overwrite:
        raise FileExistsError(
            f"Prepared dataset already exists at '{target_root}'. "
            "Pass --overwrite (or overwrite=True) to proceed without losing track of existing files."
        )

    progress("[1/4] Inspecting source dataset...")
    inspection = inspect_source_dataset(source_dir, settings=settings, deep_validate=False)
    files_by_category = inspection.pop("_files_by_category")

    if inspection["missing_categories"]:
        missing = ", ".join(inspection["missing_categories"])
        raise FileNotFoundError(
            f"Missing required category folder(s) [{missing}] under '{source_dir}'."
        )
    if inspection["total_files_scanned"] == 0:
        raise ValueError(f"Source dataset at '{source_dir}' is empty (0 files in good/defective).")

    raw_counts = inspection["raw_counts_by_category"]
    progress(
        f"Found: Good={raw_counts.get('good', 0)}, Defective={raw_counts.get('defective', 0)} "
        f"(total={inspection['total_files_scanned']})"
    )
    if inspection["has_annotations"]:
        progress(f"  Annotation files detected: {len(inspection['annotation_files_found'])}")
    else:
        progress("  Annotation files detected: None (classification folder structure)")

    progress("[2/4] & [3/4] Organizing dataset and validating images...")
    records, excluded, validation = organize_and_validate(
        source_dir,
        target_root,
        settings=settings,
        files_by_category=files_by_category,
        progress=progress,
    )

    # Populate Step 1 deep-scan fields from our single-pass validation so nothing is decoded twice.
    inspection["supported_formats_found"] = validation["formats"]
    inspection["corrupted_or_unreadable_count"] = validation["invalid_images"]
    inspection["corrupted_or_unreadable"] = [
        {"file": e.source_path, "category": e.label, "reason": e.reason} for e in excluded
    ]
    inspection["exact_duplicate_count"] = validation["exact_duplicate_extra_images"]

    if validation["invalid_images"] > 0:
        progress(f"  [Warning] Excluded {validation['invalid_images']} invalid/corrupted file(s) (see report).")

    progress(f"[4/4] Splitting dataset (70% train / 20% val / 10% test, seed={seed})...")
    split_info = split_and_export(records, target_root, seed=seed, progress=progress)

    for split_name in SPLITS:
        sc = split_info["split_counts"][split_name]
        progress(f"  {split_name.capitalize():10s}: {sc['total']} (good={sc['good']}, defective={sc['defective']})")

    ready = (
        not validation["missing_categories"]
        and validation["valid_images"] > 0
        and split_info["leaking_duplicate_groups"] == 0
        and split_info["both_classes_present_in_all_splits"]
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_root": str(target_root),
        "ready_for_training": ready,
        "step1_inspection": inspection,
        "step3_validation": validation,
        "step4_split": split_info,
    }

    (target_root / "dataset_preparation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (target_root / "dataset_preparation_report.md").write_text(
        _render_markdown_report(report), encoding="utf-8"
    )
    progress("Dataset preparation completed successfully.")
    return report
