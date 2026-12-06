"""Read-only dataset validation for Stage 5 YOLO export readiness."""
from __future__ import annotations

from backend.config import Settings
from backend.database import annotations as annotation_repo
from backend.database import images as image_repo
from backend.database import products as product_repo
from backend.services import dataset_service, filesystem_dataset_service, image_service, split_service
from backend.utils import utc_now_iso

DEFAULT_SPLIT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
DEFAULT_SPLIT_SEED = 42
_BOUNDARY_EPSILON = 1e-6


def _issue(code: str, message: str, image_id: int | None = None) -> dict:
    return {"code": code, "message": message, "image_id": image_id}


def validate_dataset(conn, settings: Settings, dataset_id: int) -> dict:
    """Validate images, classifications, annotations, categories, and splits for a dataset."""
    dataset = dataset_service.get_dataset(conn, dataset_id, settings)
    if dataset.get("source_type") == "filesystem" and dataset.get("source_path"):
        return filesystem_dataset_service.validate_filesystem_dataset_report(conn, settings, dataset)
    images = image_repo.for_dataset(conn, dataset_id)
    annotation_sets = annotation_repo.get_for_dataset(conn, dataset_id)
    sets_by_image = {item["image_id"]: item for item in annotation_sets}

    all_categories = product_repo.list_categories(conn, dataset["product_id"])
    categories_by_id = {cat["id"]: cat for cat in all_categories}
    defect_categories = [cat for cat in all_categories if not cat["is_ok"]]
    category_counts = {cat["id"]: 0 for cat in defect_categories}

    errors: list[dict] = []
    warnings: list[dict] = []

    if not defect_categories:
        errors.append(_issue("no_defect_categories", "No defect categories are defined for this product."))

    consistency = image_service.consistency_check(conn, settings, dataset_id)
    missing_image_ids = {m["image_id"] for m in consistency["missing_files"]}
    for missing in consistency["missing_files"]:
        errors.append(
            _issue(
                "missing_file",
                f"Image {missing['image_id']} ({missing['stored_filename']}) is missing on disk.",
                missing["image_id"],
            )
        )
    if consistency["orphan_files"]:
        warnings.append(
            _issue(
                "orphan_files",
                f"{len(consistency['orphan_files'])} orphan file(s) exist on disk without database records.",
            )
        )

    if not images:
        errors.append(_issue("empty_dataset", "Dataset contains no images."))

    ok_images = 0
    ng_images = 0
    unlabelled_images = 0
    needs_review_images = 0
    total_annotations = 0
    eligible_images: list[dict] = []

    for img in images:
        image_id = img["id"]
        filename = img["original_filename"]
        image_valid = image_id not in missing_image_ids

        width = img["width"]
        height = img["height"]
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            errors.append(
                _issue(
                    "invalid_dimensions",
                    f"Image {image_id} ({filename}) has invalid dimensions ({width}x{height}).",
                    image_id,
                )
            )
            image_valid = False

        label_status = img["label_status"]
        ann_set = sets_by_image.get(image_id)

        if label_status == "unlabelled":
            unlabelled_images += 1
            errors.append(_issue("unlabelled_image", f"Image {image_id} ({filename}) is unlabelled.", image_id))
            continue

        if label_status == "needs_review":
            needs_review_images += 1
            errors.append(
                _issue("needs_review_image", f"Image {image_id} ({filename}) is marked needs_review.", image_id)
            )
            continue

        if label_status != "labelled" or not ann_set or ann_set["result"] not in ("OK", "NG"):
            errors.append(
                _issue(
                    "missing_classification",
                    f"Image {image_id} ({filename}) has no valid OK/NG classification.",
                    image_id,
                )
            )
            continue

        result = ann_set["result"]
        boxes = ann_set["annotations"]

        if result == "OK":
            ok_images += 1
            if boxes:
                errors.append(
                    _issue(
                        "ok_with_boxes",
                        f"OK image {image_id} ({filename}) must not contain defect bounding boxes (found {len(boxes)}).",
                        image_id,
                    )
                )
                image_valid = False
        else:
            ng_images += 1
            if not boxes:
                errors.append(
                    _issue(
                        "ng_without_boxes",
                        f"NG image {image_id} ({filename}) must have at least one defect bounding box.",
                        image_id,
                    )
                )
                image_valid = False

        for box in boxes:
            total_annotations += 1
            x, y, w, h = box.get("x"), box.get("y"), box.get("width"), box.get("height")
            if (
                any(v is None or not isinstance(v, (int, float)) for v in (x, y, w, h))
                or x < 0
                or x > 1
                or y < 0
                or y > 1
                or w <= 0
                or w > 1
                or h <= 0
                or h > 1
                or (x + w) > 1.0 + _BOUNDARY_EPSILON
                or (y + h) > 1.0 + _BOUNDARY_EPSILON
            ):
                errors.append(
                    _issue(
                        "invalid_bbox",
                        f"Image {image_id} ({filename}) has a bounding box with invalid normalized coordinates.",
                        image_id,
                    )
                )
                image_valid = False

            cat_id = box.get("category_id")
            cat = categories_by_id.get(cat_id)
            if not cat:
                errors.append(
                    _issue(
                        "invalid_category",
                        f"Image {image_id} ({filename}) references unknown or wrong-product defect category {cat_id}.",
                        image_id,
                    )
                )
                image_valid = False
            elif cat["is_ok"]:
                errors.append(
                    _issue(
                        "ok_category_in_box",
                        f"Image {image_id} ({filename}) uses OK category '{cat['name']}' on a bounding box.",
                        image_id,
                    )
                )
                image_valid = False
            else:
                category_counts[cat_id] = category_counts.get(cat_id, 0) + 1

        if image_valid:
            eligible_images.append(img)

    if eligible_images:
        groups = split_service.build_groups(eligible_images)
        plan = split_service.plan_split(groups, DEFAULT_SPLIT_RATIOS, DEFAULT_SPLIT_SEED)
        split_counts = {name: sum(len(group) for group in plan[name]) for name in split_service.SPLITS}

        split_of = {
            img_id: name
            for name, split_groups in plan.items()
            for group in split_groups
            for img_id in group
        }
        leaking = sum(1 for group in groups if len({split_of[img_id] for img_id in group}) > 1)
        if leaking > 0:
            errors.append(_issue("split_leakage", f"{leaking} sample group(s) span multiple splits."))

        if split_counts["train"] == 0:
            errors.append(_issue("empty_train_split", "The 'train' split has 0 images."))
        for name in ("val", "test"):
            if split_counts[name] == 0:
                warnings.append(
                    _issue(
                        "empty_split",
                        f"The '{name}' split is empty: only {len(groups)} independent group(s) available.",
                    )
                )
        if len(groups) < 3:
            warnings.append(
                _issue(
                    "insufficient_groups",
                    f"Only {len(groups)} independent sample group(s) available for a 70/20/10 train/val/test split.",
                )
            )
        if not any(img.get("sample_id") for img in eligible_images):
            warnings.append(
                _issue(
                    "missing_sample_ids",
                    "No sample_id values are set; only byte-identical duplicates are grouped.",
                )
            )
    else:
        split_counts = {name: 0 for name in split_service.SPLITS}

    categories_out = [
        {
            "class_id": idx,
            "category_id": cat["id"],
            "name": cat["name"],
            "annotation_count": category_counts.get(cat["id"], 0),
        }
        for idx, cat in enumerate(defect_categories)
    ]

    ready_for_export = len(errors) == 0 and len(images) > 0
    return {
        "dataset_id": dataset_id,
        "status": "READY" if ready_for_export else "NOT_READY",
        "ready_for_export": ready_for_export,
        "validated_at": utc_now_iso(),
        "summary": {
            "total_images": len(images),
            "ok_images": ok_images,
            "ng_images": ng_images,
            "unlabelled_images": unlabelled_images,
            "needs_review_images": needs_review_images,
            "total_annotations": total_annotations,
        },
        "categories": categories_out,
        "splits": split_counts,
        "errors": errors,
        "warnings": warnings,
    }
