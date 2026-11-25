"""Validation and transactional save/load for manual image annotations."""
from __future__ import annotations

from backend.database import annotations as repo
from backend.errors import NotFoundError, ValidationFailed
from backend.services.image_service import get_image
from backend.utils import utc_now_iso


def get_annotations(conn, image_id: int) -> dict:
    get_image(conn, image_id)
    saved = repo.get_for_image(conn, image_id)
    if not saved:
        return {"image_id": image_id, "result": None, "annotations": [], "updated_at": None}
    return {
        "image_id": image_id,
        "result": saved["result"],
        "annotations": saved["annotations"],
        "updated_at": saved["updated_at"],
    }


def save_annotations(conn, image_id: int, result: str, annotations: list[dict]) -> dict:
    image = get_image(conn, image_id)
    category_ids = {box["category_id"] for box in annotations}
    if category_ids:
        placeholders = ",".join("?" for _ in category_ids)
        rows = conn.execute(
            f"SELECT id, product_id, is_ok FROM defect_categories WHERE id IN ({placeholders})",
            tuple(category_ids),
        ).fetchall()
        categories = {row["id"]: dict(row) for row in rows}
        for category_id in category_ids:
            category = categories.get(category_id)
            if not category:
                raise NotFoundError(f"Defect category {category_id} was not found.")
            if category["product_id"] != image["product_id"]:
                raise ValidationFailed("Every defect category must belong to the image's product.")
            if category["is_ok"]:
                raise ValidationFailed("The OK category cannot be used for a defect bounding box.")

    now = utc_now_iso()
    with conn:
        existing = repo.get_for_image(conn, image_id)
        if existing:
            set_id = existing["id"]
            repo.update_set(conn, set_id, result, now)
            repo.delete_boxes(conn, set_id)
        else:
            set_id = repo.create_set(conn, image_id, result, now)
        for box in annotations:
            repo.insert_box(conn, set_id, box)
        conn.execute(
            "UPDATE dataset_images SET label_status = 'labelled', updated_at = ? WHERE id = ?",
            (now, image_id),
        )
    return get_annotations(conn, image_id)
