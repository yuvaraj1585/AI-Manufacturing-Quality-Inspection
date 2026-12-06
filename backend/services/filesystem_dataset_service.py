"""Read-only integration for filesystem-backed classification datasets (e.g. ``dataset/tyre``).

Allows the platform to discover, register, inspect, validate, and safely serve thumbnails/previews
from pre-split directory datasets (``<split>/<class>/<image>``) without copying or modifying
any original images.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import sqlite3
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import PROJECT_ROOT, Settings
from backend.database import datasets as dataset_repo
from backend.database import products as product_repo
from backend.errors import ConflictError, NotFoundError, StorageError, ValidationFailed
from backend.services.storage import Storage
from backend.training.train_classifier import IMAGE_EXTENSIONS, validate_dataset as validate_fs_structure
from backend.utils import utc_now_iso

logger = logging.getLogger("app.fs_datasets")

SPLITS = ("train", "val", "test")
_OK_CLASS_NAMES = frozenset({"good", "ok", "ok (good)", "pass", "normal", "clean", "no_defect", "no-defect", "healthy"})
_FORMAT_BY_SUFFIX = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".bmp": "BMP",
}

_scan_cache_lock = threading.Lock()
_scan_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}


def _project_root(settings: Settings | None) -> Path:
    return settings.project_root if settings else PROJECT_ROOT


def resolve_dataset_path(source_path: str | Path, settings: Settings | None = None) -> Path:
    """Resolve a stored or user-supplied dataset directory path."""
    root = _project_root(settings).resolve()
    raw = Path(str(source_path).strip())
    if raw.is_absolute():
        return raw.resolve()
    return (root / raw).resolve()


def canonical_source_path(dataset_dir: Path, settings: Settings | None = None) -> str:
    """Store paths relative to project_root when inside the project so DB records stay portable."""
    root = _project_root(settings).resolve()
    resolved = dataset_dir.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)


def encode_fs_token(rel_path: str) -> str:
    """Encode a dataset-relative POSIX path as a URL-safe opaque token."""
    raw = rel_path.replace("\\", "/").encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_fs_token(token: str) -> str:
    """Decode a URL-safe token back into a dataset-relative POSIX path."""
    if not token or len(token) > 1024:
        raise ValidationFailed("Invalid image token.", code="invalid_fs_token")
    padded = token + "=" * (-len(token) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
    except Exception:
        raise ValidationFailed("Invalid image token.", code="invalid_fs_token") from None
    if not decoded or decoded.startswith("/") or "\\" in decoded or ".." in Path(decoded).parts:
        raise ValidationFailed("Invalid image token path.", code="invalid_fs_token")
    return decoded


def resolve_fs_image_path(dataset_root: Path, token: str) -> Path:
    """Resolve an opaque token safely inside ``dataset_root`` without allowing traversal."""
    rel = decode_fs_token(token)
    base = dataset_root.resolve()
    candidate = (base / rel).resolve()
    if base != candidate and base not in candidate.parents:
        raise ValidationFailed("Image path escapes dataset directory.", code="invalid_fs_token")
    if candidate.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValidationFailed("Unsupported image file extension.", code="invalid_fs_token")
    if not candidate.is_file():
        raise NotFoundError("Filesystem dataset image was not found on disk.", code="file_missing")
    return candidate


def _dir_signature(dataset_root: Path) -> tuple[int, int]:
    """Compute a fast (file_count, max_mtime_ns) signature across split folders."""
    count = 0
    max_mtime = 0
    for split in SPLITS:
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            continue
        try:
            with os.scandir(split_dir) as cls_entries:
                for cls_entry in cls_entries:
                    if not cls_entry.is_dir() or cls_entry.name.startswith("."):
                        continue
                    with os.scandir(cls_entry.path) as files:
                        for f in files:
                            if f.is_file() and os.path.splitext(f.name)[1].lower() in IMAGE_EXTENSIONS:
                                count += 1
                                st = f.stat()
                                if st.st_mtime_ns > max_mtime:
                                    max_mtime = st.st_mtime_ns
        except OSError:
            continue
    return count, max_mtime


def _read_image_metadata(path: Path) -> tuple[int, int, str]:
    suffix = path.suffix.lower()
    fallback_fmt = _FORMAT_BY_SUFFIX.get(suffix, "JPEG")
    try:
        with Image.open(path) as img:
            w, h = img.size
            fmt = img.format or fallback_fmt
            return int(w), int(h), str(fmt).upper()
    except (UnidentifiedImageError, OSError, ValueError):
        return 0, 0, fallback_fmt


def inspect_filesystem_dataset(dataset_root: Path) -> dict[str, Any]:
    """Scan a filesystem dataset directory (cached by directory file count & mtime).

    Never modifies or copies any files in ``dataset_root``.
    """
    resolved = dataset_root.resolve()
    if not resolved.is_dir():
        return {
            "exists": False,
            "total_images": 0,
            "total_size_bytes": 0,
            "splits": {"train": 0, "val": 0, "test": 0},
            "classes": [],
            "class_counts": {},
            "split_class_counts": {},
            "format_distribution": {},
            "dimensions": {
                "min_width": None,
                "max_width": None,
                "avg_width": None,
                "min_height": None,
                "max_height": None,
                "avg_height": None,
                "common_resolutions": [],
            },
            "files": [],
        }

    sig = _dir_signature(resolved)
    cache_key = str(resolved)
    with _scan_cache_lock:
        cached = _scan_cache.get(cache_key)
        if cached and cached[0] == sig:
            return cached[1]

    split_totals: dict[str, int] = {s: 0 for s in SPLITS}
    class_totals: Counter[str] = Counter()
    split_class_counts: dict[str, dict[str, int]] = {s: {} for s in SPLITS}
    formats: Counter[str] = Counter()
    resolutions: Counter[tuple[int, int]] = Counter()
    files_list: list[dict[str, Any]] = []

    total_bytes = 0
    min_w: int | None = None
    max_w: int | None = None
    min_h: int | None = None
    max_h: int | None = None
    sum_w = 0
    sum_h = 0
    dim_count = 0

    discovered_classes: set[str] = set()
    for split in SPLITS:
        split_dir = resolved / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted((d for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith(".")), key=lambda d: d.name.lower()):
            cls_name = cls_dir.name
            discovered_classes.add(cls_name)
            cls_count = 0
            for entry in sorted(cls_dir.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_file() or entry.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                st = entry.stat()
                rel = entry.relative_to(resolved).as_posix()
                w, h, fmt = _read_image_metadata(entry)
                fmt_norm = "JPEG" if fmt in ("JPG", "JPEG") else fmt
                formats[fmt_norm] += 1
                total_bytes += st.st_size
                cls_count += 1
                if w > 0 and h > 0:
                    dim_count += 1
                    sum_w += w
                    sum_h += h
                    min_w = w if min_w is None else min(min_w, w)
                    max_w = w if max_w is None else max(max_w, w)
                    min_h = h if min_h is None else min(min_h, h)
                    max_h = h if max_h is None else max(max_h, h)
                    resolutions[(w, h)] += 1

                mtime_iso = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
                is_ok = cls_name.strip().lower() in _OK_CLASS_NAMES
                files_list.append({
                    "rel_path": rel,
                    "token": encode_fs_token(rel),
                    "filename": entry.name,
                    "split": split,
                    "class_label": cls_name,
                    "label_result": "OK" if is_ok else "NG",
                    "file_size": st.st_size,
                    "width": w,
                    "height": h,
                    "format": fmt_norm if fmt_norm in ("JPEG", "PNG", "WEBP") else "JPEG",
                    "mtime": mtime_iso,
                    "mtime_ns": st.st_mtime_ns,
                })
            split_class_counts[split][cls_name] = cls_count
            split_totals[split] += cls_count
            class_totals[cls_name] += cls_count

    ordered_classes = sorted(discovered_classes)
    for split in SPLITS:
        for cls_name in ordered_classes:
            split_class_counts[split].setdefault(cls_name, 0)

    common_res = [
        {"width": w, "height": h, "count": cnt}
        for (w, h), cnt in sorted(resolutions.items(), key=lambda kv: (-kv[1], -kv[0][0]))[:10]
    ]

    result = {
        "exists": True,
        "total_images": len(files_list),
        "total_size_bytes": total_bytes,
        "splits": split_totals,
        "classes": ordered_classes,
        "class_counts": {c: class_totals[c] for c in ordered_classes},
        "split_class_counts": split_class_counts,
        "format_distribution": dict(formats.most_common()),
        "dimensions": {
            "min_width": min_w,
            "max_width": max_w,
            "avg_width": round(sum_w / dim_count, 1) if dim_count else None,
            "min_height": min_h,
            "max_height": max_h,
            "avg_height": round(sum_h / dim_count, 1) if dim_count else None,
            "common_resolutions": common_res,
        },
        "files": files_list,
    }
    with _scan_cache_lock:
        _scan_cache[cache_key] = (sig, result)
    return result


def get_dataset_fs_summary(dataset: dict, settings: Settings | None = None) -> dict[str, Any] | None:
    """Return summary stats (without file list) for a filesystem dataset row."""
    if dataset.get("source_type") != "filesystem" or not dataset.get("source_path"):
        return None
    ds_dir = resolve_dataset_path(dataset["source_path"], settings)
    scanned = inspect_filesystem_dataset(ds_dir)
    return {k: v for k, v in scanned.items() if k != "files"}


def list_filesystem_images(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    product_id: int | None = None,
    dataset_id: int | None = None,
    label_status: str | None = None,
    image_format: str | None = None,
    split: str | None = None,
    class_label: str | None = None,
    text: str | None = None,
) -> list[dict[str, Any]]:
    """Return Gallery-compatible image entries for matching filesystem datasets."""
    if label_status and label_status != "labelled":
        return []

    sql = (
        "SELECT d.*, p.name AS product_name, p.slug AS product_slug "
        "FROM datasets d JOIN products p ON p.id = d.product_id "
        "WHERE d.source_type = 'filesystem' AND d.source_path IS NOT NULL"
    )
    params: list[Any] = []
    if product_id is not None:
        sql += " AND d.product_id = ?"
        params.append(product_id)
    if dataset_id is not None:
        sql += " AND d.id = ?"
        params.append(dataset_id)

    ds_rows = conn.execute(sql, params).fetchall()
    items: list[dict[str, Any]] = []
    needle = text.lower() if text else None

    for ds in ds_rows:
        ds_dir = resolve_dataset_path(ds["source_path"], settings)
        scanned = inspect_filesystem_dataset(ds_dir)
        for f in scanned["files"]:
            if split and f["split"] != split:
                continue
            if class_label and f["class_label"].lower() != class_label.lower():
                continue
            if image_format and f["format"] != image_format:
                continue
            if needle and needle not in f["filename"].lower() and needle not in f["rel_path"].lower():
                continue

            token = f["token"]
            items.append({
                "id": None,
                "uid": f"fs:{ds['id']}:{token}",
                "dataset_id": ds["id"],
                "dataset_name": ds["name"],
                "product_id": ds["product_id"],
                "product_name": ds["product_name"],
                "original_filename": f["filename"],
                "stored_filename": f["rel_path"],
                "file_size": f["file_size"],
                "width": f["width"],
                "height": f["height"],
                "format": f["format"],
                "sha256": "",
                "sample_id": f"{f['split']}/{f['class_label']}",
                "label_status": "labelled",
                "label_result": f["label_result"],
                "class_label": f["class_label"],
                "split": f["split"],
                "source_type": "filesystem",
                "read_only": True,
                "fs_token": token,
                "uploaded_at": f["mtime"],
                "updated_at": f["mtime"],
                "file_url": f"/api/datasets/{ds['id']}/fs-images/file?token={token}",
                "thumbnail_url": f"/api/datasets/{ds['id']}/fs-images/thumbnail?token={token}",
                "duplicate_of": None,
                "_sort_ts": f["mtime_ns"],
            })
    return items


def _flatten_on_white(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def fs_thumbnail_path(
    settings: Settings,
    product_id: int,
    dataset_id: int,
    dataset_root: Path,
    token: str,
    size: int = 256,
) -> Path:
    """Return a cached JPEG thumbnail inside ``datasets/processed`` for a filesystem dataset image."""
    size = max(32, min(1024, size))
    source = resolve_fs_image_path(dataset_root, token)
    digest = hashlib.sha1(f"{dataset_id}:{token}".encode("utf-8")).hexdigest()[:24]
    folder = Storage(settings).processed_dir(product_id, dataset_id) / "fs_thumbnails"
    target = folder / f"{digest}_{size}.jpg"
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / f"{digest}_{size}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with Image.open(source) as img:
            img = ImageOps.exif_transpose(img)
            img.thumbnail((size, size))
            _flatten_on_white(img).save(temp, format="JPEG", quality=85)
        os.replace(temp, target)
    except Exception as exc:
        temp.unlink(missing_ok=True)
        raise StorageError("The preview could not be generated.") from exc
    return target


def sync_filesystem_datasets(conn: sqlite3.Connection, settings: Settings) -> list[int]:
    """Ensure every product with a prepared ``dataset/<slug>/`` folder has one filesystem dataset record."""
    root = _project_root(settings)
    base_dir = root / "dataset"
    if not base_dir.is_dir():
        return []

    created_ids: list[int] = []
    products = conn.execute("SELECT id, name, slug FROM products").fetchall()
    now = utc_now_iso()

    with conn:
        for p in products:
            slug = p["slug"]
            ds_dir = base_dir / slug
            if not ds_dir.is_dir():
                continue
            check = validate_fs_structure(ds_dir)
            if not check.valid and not (ds_dir / "train").is_dir():
                continue

            canonical = canonical_source_path(ds_dir, settings)
            existing = conn.execute(
                """
                SELECT id, name, source_type, source_path
                FROM datasets
                WHERE product_id = ?
                  AND (source_type = 'filesystem' OR source_path = ? OR name = ?)
                LIMIT 1
                """,
                (p["id"], canonical, f"__training__{slug}"),
            ).fetchone()
            if existing:
                if existing["source_type"] != "filesystem" or existing["source_path"] != canonical:
                    conn.execute(
                        "UPDATE datasets SET source_type = 'filesystem', source_path = ?, is_read_only = 1, updated_at = ? WHERE id = ?",
                        (canonical, now, existing["id"]),
                    )
                continue

            candidate_name = f"{p['name']} (dataset/{slug})"
            if dataset_repo.name_taken(conn, p["id"], candidate_name):
                candidate_name = f"dataset/{slug}"
            if dataset_repo.name_taken(conn, p["id"], candidate_name):
                candidate_name = f"Filesystem dataset ({slug})"

            cur = conn.execute(
                """
                INSERT INTO datasets (product_id, name, description, source_type, source_path, is_read_only, created_at, updated_at)
                VALUES (?, ?, ?, 'filesystem', ?, 1, ?, ?)
                """,
                (
                    p["id"],
                    candidate_name,
                    f"Pre-split classification dataset on disk ({canonical})",
                    canonical,
                    now,
                    now,
                ),
            )
            created_ids.append(cur.lastrowid)
            logger.info("auto-registered filesystem dataset", extra={"product_id": p["id"], "dataset_id": cur.lastrowid, "path": canonical})
    return created_ids


def register_filesystem_dataset(
    conn: sqlite3.Connection,
    settings: Settings,
    product_id: int,
    source_path: str,
    name: str | None = None,
    description: str = "",
) -> dict[str, Any]:
    """Manually register an existing filesystem classification dataset directory for a product."""
    product = product_repo.get(conn, product_id)
    if not product:
        raise NotFoundError(f"Product {product_id} was not found.")

    ds_dir = resolve_dataset_path(source_path, settings)
    check = validate_fs_structure(ds_dir)
    if not check.valid:
        raise ValidationFailed(
            "Filesystem dataset validation failed: " + "; ".join(check.errors),
            code="invalid_filesystem_dataset",
            details={"errors": check.errors, "warnings": check.warnings},
        )

    canonical = canonical_source_path(ds_dir, settings)
    dup = conn.execute(
        "SELECT id, name FROM datasets WHERE product_id = ? AND source_type = 'filesystem' AND source_path = ?",
        (product_id, canonical),
    ).fetchone()
    if dup:
        raise ConflictError(
            f"This filesystem dataset '{canonical}' is already registered for {product['name']} as '{dup['name']}'.",
            code="dataset_already_registered",
        )

    clean_name = (name or "").strip() or f"{product['name']} ({canonical})"
    if dataset_repo.name_taken(conn, product_id, clean_name):
        raise ConflictError(f"This product already has a dataset named '{clean_name}'.")

    desc = description.strip() or f"Filesystem classification dataset at {canonical}"
    now = utc_now_iso()
    try:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO datasets (product_id, name, description, source_type, source_path, is_read_only, created_at, updated_at)
                VALUES (?, ?, ?, 'filesystem', ?, 1, ?, ?)
                """,
                (product_id, clean_name, desc, canonical, now, now),
            )
            ds_id = cur.lastrowid
    except sqlite3.IntegrityError:
        raise ConflictError(f"This product already has a dataset named '{clean_name}'.") from None

    return dataset_repo.get(conn, ds_id)


def _load_optional_reports(dataset_dir: Path, settings: Settings) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    prep_file = dataset_dir / "dataset_preparation_report.json"
    if prep_file.is_file():
        try:
            reports["preparation_report"] = json.loads(prep_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    verif_file = _project_root(settings) / "backend" / "training" / "reports" / "final_dataset_verification.json"
    if verif_file.is_file():
        try:
            parsed = json.loads(verif_file.read_text(encoding="utf-8"))
            if parsed.get("dataset_dir") and Path(parsed["dataset_dir"]).resolve() == dataset_dir.resolve():
                reports["verification_report"] = parsed
        except (OSError, json.JSONDecodeError):
            pass
    return reports


def validate_filesystem_dataset_report(
    conn: sqlite3.Connection,
    settings: Settings,
    dataset: dict,
) -> dict[str, Any]:
    """Return a validation and structure report for a filesystem dataset."""
    ds_dir = resolve_dataset_path(dataset["source_path"], settings)
    check = validate_fs_structure(ds_dir)
    scanned = inspect_filesystem_dataset(ds_dir)
    reports = _load_optional_reports(ds_dir, settings)

    errors = [{"code": "fs_validation_error", "message": msg, "image_id": None} for msg in check.errors]
    warnings = [{"code": "fs_validation_warning", "message": msg, "image_id": None} for msg in check.warnings]

    ok_images = sum(cnt for cls, cnt in scanned["class_counts"].items() if cls.strip().lower() in _OK_CLASS_NAMES)
    ng_images = scanned["total_images"] - ok_images

    verif = reports.get("verification_report")
    if verif:
        for w in verif.get("unresolved_warnings", []):
            warnings.append({"code": "quality_warning", "message": w, "image_id": None})

    categories = [
        {
            "class_id": idx,
            "category_id": idx + 1,
            "name": cls_name,
            "annotation_count": scanned["class_counts"].get(cls_name, 0),
        }
        for idx, cls_name in enumerate(scanned["classes"])
    ]

    return {
        "dataset_id": dataset["id"],
        "source_type": "filesystem",
        "source_path": dataset.get("source_path"),
        "status": "READY" if check.valid else "NOT_READY",
        "ready_for_export": check.valid,
        "validated_at": utc_now_iso(),
        "summary": {
            "total_images": scanned["total_images"],
            "ok_images": ok_images,
            "ng_images": ng_images,
            "unlabelled_images": 0,
            "needs_review_images": 0,
            "total_annotations": scanned["total_images"],
        },
        "categories": categories,
        "splits": scanned["splits"],
        "split_class_counts": scanned["split_class_counts"],
        "class_counts": scanned["class_counts"],
        "format_distribution": scanned["format_distribution"],
        "dimensions": scanned["dimensions"],
        "errors": errors,
        "warnings": warnings,
        "recommendations": verif.get("recommendations", []) if verif else [],
    }
