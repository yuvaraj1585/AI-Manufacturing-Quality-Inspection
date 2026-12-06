"""YOLO annotation conversion and dataset export (Stage 5 Steps 3 & 4)."""
from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path

from backend.config import Settings
from backend.database import annotations as annotation_repo
from backend.database import images as image_repo
from backend.database import products as product_repo
from backend.errors import NotFoundError, StorageError, ValidationFailed
from backend.services import dataset_service, dataset_validation_service, split_service
from backend.services.storage import Storage
from backend.utils import utc_now_iso

_BOUNDARY_EPSILON = 1e-6
_EXPORT_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def build_yolo_class_mapping(categories: list[dict]) -> dict[int, int]:
    """Build a deterministic {category_id: yolo_class_id} mapping, excluding OK categories."""
    defect_categories = sorted(
        (cat for cat in categories if not cat.get("is_ok")),
        key=lambda cat: (cat.get("sort_order", 0), cat["id"]),
    )
    if not defect_categories:
        raise ValidationFailed("No defect categories are available for YOLO class mapping.")
    return {cat["id"]: idx for idx, cat in enumerate(defect_categories)}


def get_yolo_class_mapping(conn, product_id: int) -> tuple[dict[int, int], list[dict]]:
    """Load product categories from DB and return (class_mapping, ordered_defect_categories)."""
    categories = product_repo.list_categories(conn, product_id)
    mapping = build_yolo_class_mapping(categories)
    ordered_defects = [cat for cat in categories if not cat.get("is_ok")]
    return mapping, ordered_defects


def _is_valid_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def convert_bbox_to_yolo(box: dict, class_mapping: dict[int, int]) -> tuple[int, float, float, float, float]:
    """Validate and convert one top-left normalized box to (class_id, center_x, center_y, width, height)."""
    category_id = box.get("category_id")
    if not isinstance(category_id, int) or isinstance(category_id, bool) or category_id not in class_mapping:
        raise ValidationFailed(f"Invalid or excluded defect category_id: {category_id!r}.")

    x = box.get("x")
    y = box.get("y")
    width = box.get("width")
    height = box.get("height")

    if not all(_is_valid_number(v) for v in (x, y, width, height)):
        raise ValidationFailed("Bounding box coordinates must be finite numbers.")

    if x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0:
        raise ValidationFailed(f"Bounding box origin ({x}, {y}) must be between 0 and 1.")

    if width <= 0.0 or width > 1.0 or height <= 0.0 or height > 1.0:
        raise ValidationFailed(f"Bounding box dimensions ({width}, {height}) must be in (0, 1].")

    if (x + width) > 1.0 + _BOUNDARY_EPSILON or (y + height) > 1.0 + _BOUNDARY_EPSILON:
        raise ValidationFailed("Bounding box extends outside image boundaries.")

    center_x = min(1.0, max(0.0, x + (width / 2.0)))
    center_y = min(1.0, max(0.0, y + (height / 2.0)))
    norm_width = min(1.0, max(0.0, float(width)))
    norm_height = min(1.0, max(0.0, float(height)))
    return class_mapping[category_id], center_x, center_y, norm_width, norm_height


def format_yolo_line(class_id: int, center_x: float, center_y: float, width: float, height: float) -> str:
    """Format one YOLO label line with 6 decimal places."""
    return f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"


def generate_yolo_label_content(
    result: str | None,
    annotations: list[dict],
    class_mapping: dict[int, int],
) -> str:
    """Generate YOLO label file text for one validated image."""
    if result not in ("OK", "NG"):
        raise ValidationFailed(f"Image must have a valid OK or NG classification, got {result!r}.")

    if result == "OK":
        if annotations:
            raise ValidationFailed("An OK image cannot contain defect bounding boxes.")
        return ""

    if not annotations:
        raise ValidationFailed("An NG image must have at least one defect bounding box.")

    lines = [
        format_yolo_line(*convert_bbox_to_yolo(box, class_mapping))
        for box in annotations
    ]
    return "\n".join(lines)


def yolo_label_filename(image: dict) -> str:
    """Return a collision-safe .txt label filename matching the image's unique stored_filename."""
    stored = (image.get("stored_filename") or "").strip()
    if not stored:
        raise ValidationFailed("Image record is missing stored_filename.")
    stem = Path(stored).stem
    if not stem:
        raise ValidationFailed(f"Invalid stored_filename: {stored!r}.")
    return f"{stem}.txt"


def _yaml_scalar(value: str) -> str:
    if not value or value != value.strip() or any(ch in value for ch in ":#{}[]&*!|>'\"%@`\\"):
        return json.dumps(value)
    return value


def generate_data_yaml(ordered_defect_categories: list[dict]) -> str:
    """Generate a valid YOLO data.yaml string from ordered non-OK defect categories."""
    if not ordered_defect_categories:
        raise ValidationFailed("Cannot generate data.yaml without defect categories.")
    lines = [
        "path: .",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(ordered_defect_categories)}",
        "",
        "names:",
    ]
    for class_id, cat in enumerate(ordered_defect_categories):
        lines.append(f"  {class_id}: {_yaml_scalar(cat['name'])}")
    return "\n".join(lines) + "\n"


def export_yolo_dataset(conn, settings: Settings, dataset_id: int) -> dict:
    """Validate, split, convert, and package a dataset into a downloadable YOLO ZIP."""
    dataset = dataset_service.get_dataset(conn, dataset_id)
    report = dataset_validation_service.validate_dataset(conn, settings, dataset_id)
    if not report["ready_for_export"]:
        raise ValidationFailed(
            "Dataset is not ready for YOLO export. Resolve validation errors first.",
            code="dataset_not_ready",
            details={"errors": report["errors"], "warnings": report["warnings"]},
        )

    images = image_repo.for_dataset(conn, dataset_id)
    annotation_sets = annotation_repo.get_for_dataset(conn, dataset_id)
    sets_by_image = {item["image_id"]: item for item in annotation_sets}

    eligible_images = [
        img
        for img in images
        if img["label_status"] == "labelled"
        and img["id"] in sets_by_image
        and sets_by_image[img["id"]]["result"] in ("OK", "NG")
    ]
    if not eligible_images:
        raise ValidationFailed("No eligible labelled images found for export.", code="dataset_not_ready")

    class_mapping, ordered_defects = get_yolo_class_mapping(conn, dataset["product_id"])
    groups = split_service.build_groups(eligible_images)
    plan = split_service.plan_split(
        groups,
        dataset_validation_service.DEFAULT_SPLIT_RATIOS,
        dataset_validation_service.DEFAULT_SPLIT_SEED,
    )

    images_by_id = {img["id"]: img for img in eligible_images}
    storage = Storage(settings)
    exports_dir = storage.exports_dir(dataset["product_id"], dataset_id)
    exports_dir.mkdir(parents=True, exist_ok=True)

    export_id = uuid.uuid4().hex
    zip_filename = f"yolo_dataset_{dataset_id}_{export_id[:8]}.zip"
    final_zip_path = storage.resolve_export_zip(dataset["product_id"], dataset_id, export_id)
    split_counts = {name: 0 for name in split_service.SPLITS}

    with tempfile.TemporaryDirectory(prefix=f"yolo_export_{dataset_id}_") as tmp_root:
        tmp_path = Path(tmp_root)
        dataset_root = tmp_path / "yolo_dataset"
        for split_name in split_service.SPLITS:
            (dataset_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
            (dataset_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

        for split_name in split_service.SPLITS:
            for group in plan[split_name]:
                for image_id in group:
                    img = images_by_id[image_id]
                    ann_set = sets_by_image[image_id]
                    src_image = storage.resolve_raw(img["relative_path"])
                    if not src_image.is_file():
                        raise StorageError(f"Original image file missing for image {image_id}.")

                    dst_image = dataset_root / "images" / split_name / img["stored_filename"]
                    shutil.copy2(src_image, dst_image)

                    label_text = generate_yolo_label_content(
                        ann_set["result"], ann_set["annotations"], class_mapping
                    )
                    dst_label = dataset_root / "labels" / split_name / yolo_label_filename(img)
                    dst_label.write_text(label_text, encoding="utf-8")
                    split_counts[split_name] += 1

        (dataset_root / "data.yaml").write_text(generate_data_yaml(ordered_defects), encoding="utf-8")

        temp_zip = tmp_path / f"{export_id}.zip"
        with zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for entry_path in sorted(dataset_root.rglob("*")):
                arcname = entry_path.relative_to(tmp_path).as_posix()
                if entry_path.is_dir():
                    zf.writestr(f"{arcname}/", b"")
                elif entry_path.is_file():
                    zf.write(entry_path, arcname=arcname)

        shutil.move(str(temp_zip), str(final_zip_path))

    return {
        "export_id": export_id,
        "dataset_id": dataset_id,
        "total_images": sum(split_counts.values()),
        "splits": split_counts,
        "num_classes": len(ordered_defects),
        "zip_filename": zip_filename,
        "zip_size_bytes": final_zip_path.stat().st_size,
        "download_url": f"/api/datasets/{dataset_id}/exports/{export_id}/download",
        "created_at": utc_now_iso(),
    }


def get_export_zip_path(conn, settings: Settings, dataset_id: int, export_id: str) -> tuple[Path, str]:
    """Validate dataset_id and export_id and return (zip_path, download_filename)."""
    dataset = dataset_service.get_dataset(conn, dataset_id)
    if not _EXPORT_ID_RE.match(export_id):
        raise ValidationFailed("Invalid export_id format.", code="invalid_export_id")
    try:
        zip_path = Storage(settings).resolve_export_zip(dataset["product_id"], dataset_id, export_id)
    except ValueError:
        raise ValidationFailed("Invalid export path.", code="invalid_export_id") from None
    if not zip_path.is_file():
        raise NotFoundError(f"Export {export_id} was not found for dataset {dataset_id}.")
    return zip_path, f"yolo_dataset_{dataset_id}_{export_id[:8]}.zip"
