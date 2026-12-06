"""Classification dataset validation and preparation from database datasets.

Bridges the web platform's uploaded datasets (``datasets/raw/p<pid>/d<did>/`` + SQLite
annotations) with the YOLO classification trainer (``<split>/<class>/<image>``), without
ever modifying or overwriting original uploaded images.
"""
from __future__ import annotations

import csv
import json
import random
import re
import shutil
import sqlite3
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError

from backend.config import ALLOWED_EXTENSIONS, ALLOWED_FORMATS, Settings
from backend.database import annotations as annotation_repo
from backend.database import images as image_repo
from backend.database import products as product_repo
from backend.errors import NotFoundError, ValidationFailed
from backend.services import dataset_service, split_service
from backend.services.storage import Storage
from backend.training.train_classifier import validate_dataset as validate_fs_dataset
from backend.utils import utc_now_iso

LabelMode = Literal["auto", "binary", "category"]
SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}
DEFAULT_SEED = 42

_UNSAFE_FS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _sanitize_class_name(name: str) -> str:
    cleaned = _UNSAFE_FS_RE.sub("_", name.strip()).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        return "class"
    return cleaned


def _assign_class_groups_stratified(
    groups: list[list[int]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[list[int]]]:
    """Assign independent sample groups for one class across train/val/test without leakage.

    Guarantees at least 1 group in ``train`` and 1 group in ``val`` whenever ``len(groups) >= 2``
    and their ratios are positive, and at least 1 group in ``test`` when ``len(groups) >= 3``.
    """
    active = [s for s in SPLITS if ratios.get(s, 0) > 0]
    plan: dict[str, list[list[int]]] = {s: [] for s in SPLITS}
    if not groups or not active:
        return plan

    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)

    total = sum(len(g) for g in ordered)
    targets = {s: ratios[s] * total for s in active}
    counts = {s: 0 for s in active}

    remaining = list(ordered)
    # Seed each active split with at least one group when enough groups exist,
    # preferring smaller groups for val/test so train retains the bulk of images.
    if len(remaining) >= 2:
        for req_split in ("train", "val"):
            if req_split in active and remaining:
                chosen = remaining.pop(0) if req_split == "train" else remaining.pop(-1)
                plan[req_split].append(chosen)
                counts[req_split] += len(chosen)
        if "test" in active and len(ordered) >= 3 and remaining:
            chosen = remaining.pop(-1)
            plan["test"].append(chosen)
            counts["test"] += len(chosen)

    for group in remaining:
        best = max(active, key=lambda s: (targets[s] - counts[s], -active.index(s)))
        plan[best].append(group)
        counts[best] += len(group)

    return plan


def _validate_readable_image(path: Path) -> tuple[bool, str | None]:
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported extension '{path.suffix or '(none)'}'."
    try:
        with Image.open(path) as img:
            fmt = img.format
            width, height = img.size
            img.load()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return False, "File is corrupted or unreadable as an image."
    if fmt not in ALLOWED_FORMATS:
        return False, f"Unsupported image format '{fmt}'."
    if width <= 0 or height <= 0:
        return False, "Image has invalid dimensions."
    return True, None


def _analyze_db_dataset(
    conn: sqlite3.Connection,
    settings: Settings,
    product_id: int,
    dataset_id: int,
    *,
    label_mode: LabelMode = "auto",
    ratios: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict:
    product = product_repo.get(conn, product_id)
    if not product:
        raise NotFoundError(f"Product {product_id} was not found.")

    dataset = dataset_service.get_dataset(conn, dataset_id)
    if dataset["product_id"] != product_id:
        raise ValidationFailed(
            f"Dataset {dataset_id} belongs to product {dataset['product_id']}, not product {product_id}.",
            code="dataset_product_mismatch",
        )

    ratios = ratios or DEFAULT_RATIOS
    if abs(sum(ratios.values()) - 1.0) > 1e-3:
        raise ValidationFailed("Split ratios (train, val, test) must sum to 1.0.", details=ratios)

    images = image_repo.for_dataset(conn, dataset_id)
    annotation_sets = annotation_repo.get_for_dataset(conn, dataset_id)
    sets_by_image = {item["image_id"]: item for item in annotation_sets}

    categories = product_repo.list_categories(conn, product_id)
    categories_by_id = {c["id"]: c for c in categories}

    storage = Storage(settings)
    errors: list[str] = []
    warnings: list[str] = []

    if not images:
        errors.append(f"Dataset '{dataset['name']}' contains no images. Upload and label images before training.")

    unlabelled_count = 0
    needs_review_count = 0
    missing_annotation_count = 0
    unreadable_count = 0
    labelled_candidates: list[dict] = []

    for img in images:
        image_id = img["id"]
        filename = img["original_filename"]

        try:
            src_path = storage.resolve_raw(img["relative_path"])
        except ValueError:
            unreadable_count += 1
            errors.append(f"Image #{image_id} ({filename}) has an invalid storage path.")
            continue

        if not src_path.is_file():
            unreadable_count += 1
            errors.append(f"Image #{image_id} ({filename}) is missing on disk.")
            continue

        readable, reason = _validate_readable_image(src_path)
        if not readable:
            unreadable_count += 1
            errors.append(f"Image #{image_id} ({filename}): {reason}")
            continue

        status = img["label_status"]
        ann_set = sets_by_image.get(image_id)

        if status == "unlabelled":
            unlabelled_count += 1
            continue
        if status == "needs_review":
            needs_review_count += 1
            continue
        if status != "labelled" or not ann_set or ann_set.get("result") not in ("OK", "NG"):
            missing_annotation_count += 1
            continue

        result = ann_set["result"]
        boxes = ann_set.get("annotations") or []
        if result == "OK":
            if boxes:
                errors.append(f"OK image #{image_id} ({filename}) cannot contain defect bounding boxes.")
                continue
            labelled_candidates.append({
                "image": img,
                "src_path": src_path,
                "result": "OK",
                "category_ids": [],
                "category_names": [],
            })
        else:
            valid_cat_ids: list[int] = []
            valid_cat_names: list[str] = []
            invalid_box = False
            for box in boxes:
                cid = box.get("category_id")
                cat = categories_by_id.get(cid)
                if not cat or cat["is_ok"]:
                    invalid_box = True
                    break
                if cid not in valid_cat_ids:
                    valid_cat_ids.append(cid)
                    valid_cat_names.append(cat["name"])
            if invalid_box or not valid_cat_ids:
                errors.append(f"NG image #{image_id} ({filename}) has missing or invalid defect category annotations.")
                continue
            labelled_candidates.append({
                "image": img,
                "src_path": src_path,
                "result": "NG",
                "category_ids": valid_cat_ids,
                "category_names": valid_cat_names,
            })

    if unlabelled_count:
        errors.append(
            f"{unlabelled_count} image(s) are unlabelled. Label all images as OK or NG in Image gallery before training."
        )
    if needs_review_count:
        errors.append(
            f"{needs_review_count} image(s) are marked 'needs_review'. Finalize their labels before training."
        )
    if missing_annotation_count:
        errors.append(
            f"{missing_annotation_count} labelled image(s) are missing OK/NG classification annotations."
        )

    # Resolve label mode (auto / binary / category)
    multi_cat_items = [c for c in labelled_candidates if len(c["category_ids"]) > 1]
    resolved_mode: Literal["binary", "category"]
    if label_mode == "binary":
        resolved_mode = "binary"
    elif label_mode == "category":
        resolved_mode = "category"
        if multi_cat_items:
            sample_names = ", ".join(
                f"#{c['image']['id']} ({'/'.join(c['category_names'])})"
                for c in multi_cat_items[:3]
            )
            errors.append(
                f"{len(multi_cat_items)} NG image(s) contain multiple defect categories ({sample_names}). "
                "Multi-class classification requires one defect category per image; use binary mode instead."
            )
    else:  # auto
        if multi_cat_items:
            resolved_mode = "binary"
            warnings.append(
                f"{len(multi_cat_items)} NG image(s) have multiple defect categories; "
                "automatically using binary ('good' vs 'defective') classification."
            )
        else:
            resolved_mode = "category"

    # Build collision-safe folder names for classes
    folder_by_lower: dict[str, str] = {}
    items_by_id: dict[int, dict] = {}
    for cand in labelled_candidates:
        img = cand["image"]
        if cand["result"] == "OK":
            raw_label = "good"
        elif resolved_mode == "binary":
            raw_label = "defective"
        else:
            raw_label = cand["category_names"][0]

        sanitized = _sanitize_class_name(raw_label)
        lower_key = sanitized.lower()
        if lower_key in folder_by_lower and folder_by_lower[lower_key] != raw_label:
            # Disambiguate case-insensitive filesystem collisions (e.g. Windows)
            cid = cand["category_ids"][0] if cand["category_ids"] else "ok"
            sanitized = f"{sanitized}_{cid}"
        else:
            folder_by_lower[lower_key] = raw_label

        items_by_id[img["id"]] = {
            **cand,
            "class_label": sanitized,
        }

    class_names = sorted({item["class_label"] for item in items_by_id.values()})
    if labelled_candidates and len(class_names) < 2:
        only = class_names[0] if class_names else "none"
        errors.append(
            f"At least 2 distinct classes are required for classification training (found only '{only}')."
        )

    # Leakage-safe grouping by sample_id and sha256
    eligible_imgs = [item["image"] for item in items_by_id.values()]
    groups = split_service.build_groups(eligible_imgs) if eligible_imgs else []

    groups_by_class: dict[str, list[list[int]]] = {cls: [] for cls in class_names}
    for group in groups:
        group_labels = {items_by_id[img_id]["class_label"] for img_id in group}
        if len(group_labels) > 1:
            sample_ids = {items_by_id[img_id]["image"].get("sample_id") for img_id in group} - {None}
            sample_hint = f"sample_id={next(iter(sample_ids))}" if sample_ids else f"images {group}"
            errors.append(
                f"Sample group ({sample_hint}) contains conflicting class labels "
                f"({', '.join(sorted(group_labels))}). All photos of one physical sample must share one label."
            )
            continue
        cls_label = next(iter(group_labels))
        groups_by_class[cls_label].append(group)

    # Stratified split per class
    split_plan: dict[str, list[tuple[str, list[int]]]] = {s: [] for s in SPLITS}
    split_counts: dict[str, dict[str, int]] = {s: {cls: 0 for cls in class_names} for s in SPLITS}

    for cls_label in class_names:
        cls_groups = groups_by_class[cls_label]
        if len(cls_groups) < 2:
            img_count = sum(len(g) for g in cls_groups)
            errors.append(
                f"Class '{cls_label}' has only {len(cls_groups)} independent sample group(s) "
                f"({img_count} image(s)). At least 2 independent samples are required so both "
                f"train and validation splits contain '{cls_label}' without data leakage."
            )
            continue

        assigned = _assign_class_groups_stratified(cls_groups, ratios, seed=seed)
        for split_name in SPLITS:
            for g in assigned[split_name]:
                split_plan[split_name].append((cls_label, g))
                split_counts[split_name][cls_label] += len(g)

        if ratios.get("test", 0) > 0 and split_counts["test"][cls_label] == 0:
            warnings.append(
                f"Class '{cls_label}' has only {len(cls_groups)} independent sample group(s), "
                "so its 'test' split will be empty."
            )

    if eligible_imgs and not any(img.get("sample_id") for img in eligible_imgs):
        warnings.append(
            "No sample_id values are set; only byte-identical duplicates are grouped across splits."
        )

    # Verify zero cross-split leakage
    group_splits: dict[int, set[str]] = {}
    for split_name in SPLITS:
        for _, g in split_plan[split_name]:
            group_splits.setdefault(g[0], set()).add(split_name)
    leaking = sum(1 for sset in group_splits.values() if len(sset) > 1)
    if leaking > 0:
        errors.append(f"Detected {leaking} sample group(s) spanning multiple splits.")

    # Verify train and val have images for every class
    if len(class_names) >= 2 and not errors:
        for req_split in ("train", "val"):
            for cls_label in class_names:
                if split_counts[req_split][cls_label] == 0:
                    errors.append(f"Class '{cls_label}' has 0 images in required split '{req_split}'.")

    valid = len(errors) == 0 and len(eligible_imgs) > 0
    return {
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
        "class_names": class_names,
        "split_counts": split_counts,
        "resolved_label_mode": resolved_mode,
        "total_images": len(images),
        "labelled_images": len(labelled_candidates),
        "unlabelled_images": unlabelled_count,
        "needs_review_images": needs_review_count,
        "_dataset": dataset,
        "_product": product,
        "_items_by_id": items_by_id,
        "_split_plan": split_plan,
        "_ratios": ratios,
        "_seed": seed,
    }


def validate_db_dataset_for_classification(
    conn: sqlite3.Connection,
    settings: Settings,
    product_id: int,
    dataset_id: int,
    *,
    label_mode: LabelMode = "auto",
    ratios: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Read-only check of whether a DB dataset can be prepared for classification training."""
    analysis = _analyze_db_dataset(
        conn, settings, product_id, dataset_id, label_mode=label_mode, ratios=ratios, seed=seed
    )
    return {k: v for k, v in analysis.items() if not k.startswith("_")}


def prepare_classification_dataset(
    conn: sqlite3.Connection,
    settings: Settings,
    product_id: int,
    dataset_id: int,
    *,
    label_mode: LabelMode = "auto",
    ratios: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[Path, dict]:
    """Validate and copy a DB dataset into a leakage-safe YOLO classification directory.

    Originals under ``datasets/raw/`` are never modified or moved.
    """
    analysis = _analyze_db_dataset(
        conn, settings, product_id, dataset_id, label_mode=label_mode, ratios=ratios, seed=seed
    )
    public_report = {k: v for k, v in analysis.items() if not k.startswith("_")}
    if not analysis["valid"]:
        raise ValidationFailed(
            "Dataset validation failed: " + "; ".join(analysis["errors"]),
            code="dataset_not_ready",
            details=public_report,
        )

    items_by_id: dict[int, dict] = analysis["_items_by_id"]
    split_plan: dict[str, list[tuple[str, list[int]]]] = analysis["_split_plan"]
    class_names: list[str] = analysis["class_names"]

    storage = Storage(settings)
    cls_base = storage.processed_dir(product_id, dataset_id) / "classification"
    cls_base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prep_dir = cls_base / f"prep_{stamp}_{uuid.uuid4().hex[:6]}"
    prep_dir.mkdir(parents=True, exist_ok=True)

    for split_name in SPLITS:
        if split_name == "test" and sum(analysis["split_counts"]["test"].values()) == 0:
            continue
        for cls_label in class_names:
            (prep_dir / split_name / cls_label).mkdir(parents=True, exist_ok=True)

    split_rows: list[dict] = []
    for split_name in SPLITS:
        for group_idx, (cls_label, group_ids) in enumerate(split_plan[split_name], start=1):
            for img_id in group_ids:
                item = items_by_id[img_id]
                img = item["image"]
                src_path: Path = item["src_path"]
                dst_path = prep_dir / split_name / cls_label / img["stored_filename"]
                shutil.copy2(src_path, dst_path)
                split_rows.append({
                    "image_id": img_id,
                    "original_filename": img["original_filename"],
                    "stored_filename": img["stored_filename"],
                    "relative_path": dst_path.relative_to(prep_dir).as_posix(),
                    "class_label": cls_label,
                    "split": split_name,
                    "sample_id": img.get("sample_id") or "",
                    "sha256": img["sha256"],
                    "group_key": f"{split_name}_{cls_label}_{group_idx}",
                })

    csv_path = prep_dir / "splits.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "original_filename",
                "stored_filename",
                "relative_path",
                "class_label",
                "split",
                "sample_id",
                "sha256",
                "group_key",
            ],
        )
        writer.writeheader()
        writer.writerows(split_rows)

    manifest = {
        "prepared_at": utc_now_iso(),
        "product_id": product_id,
        "dataset_id": dataset_id,
        "dataset_name": analysis["_dataset"]["name"],
        "label_mode": analysis["resolved_label_mode"],
        "seed": analysis["_seed"],
        "ratios": analysis["_ratios"],
        "class_names": class_names,
        "split_counts": analysis["split_counts"],
        "total_images": len(split_rows),
        "warnings": analysis["warnings"],
    }
    (prep_dir / "preparation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    fs_check = validate_fs_dataset(prep_dir)
    if not fs_check.valid:
        raise ValidationFailed(
            "Prepared dataset failed structure validation: " + "; ".join(fs_check.errors),
            code="dataset_not_ready",
            details={"errors": fs_check.errors, "warnings": fs_check.warnings},
        )

    return prep_dir, public_report
