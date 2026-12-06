"""Dataset business rules."""
from __future__ import annotations

import logging
import sqlite3

from backend.config import Settings
from backend.database import datasets as repo
from backend.database import images as image_repo
from backend.database import products as product_repo
from backend.errors import ConflictError, NotFoundError
from backend.services import filesystem_dataset_service as fs_service
from backend.services.storage import Storage
from backend.utils import utc_now_iso

logger = logging.getLogger("app.datasets")


def _enrich_dataset(conn, row: dict, settings: Settings | None = None) -> dict:
    data = dict(row)
    if data.get("source_type") == "filesystem" and data.get("source_path"):
        summary = fs_service.get_dataset_fs_summary(data, settings)
        if summary and summary["exists"]:
            data["image_count"] = summary["total_images"]
            data["total_size_bytes"] = summary["total_size_bytes"]
            data["splits"] = summary["splits"]
            data["class_counts"] = summary["class_counts"]
            data["split_class_counts"] = summary["split_class_counts"]
        else:
            data["total_size_bytes"] = 0
            data["splits"] = {"train": 0, "val": 0, "test": 0}
            data["class_counts"] = {}
            data["split_class_counts"] = {}
    else:
        size_row = conn.execute(
            "SELECT COALESCE(SUM(file_size), 0) FROM dataset_images WHERE dataset_id = ?",
            (data["id"],),
        ).fetchone()
        data["total_size_bytes"] = int(size_row[0]) if size_row else 0
    return data


def get_dataset(conn, dataset_id: int, settings: Settings | None = None) -> dict:
    dataset = repo.get(conn, dataset_id)
    if not dataset:
        raise NotFoundError(f"Dataset {dataset_id} was not found.")
    return _enrich_dataset(conn, dataset, settings)


def list_datasets(conn, product_id: int | None = None, settings: Settings | None = None) -> list[dict]:
    if product_id is not None and not product_repo.get(conn, product_id):
        raise NotFoundError(f"Product {product_id} was not found.")
    return [_enrich_dataset(conn, row, settings) for row in repo.list_all(conn, product_id)]


def create_dataset(conn, settings: Settings, product_id: int, name: str, description: str = "") -> dict:
    if not product_repo.get(conn, product_id):
        raise NotFoundError(f"Product {product_id} was not found.")
    if repo.name_taken(conn, product_id, name):
        raise ConflictError(f"This product already has a dataset named '{name}'.")
    try:
        with conn:
            dataset_id = repo.insert(conn, product_id, name, description, utc_now_iso())
    except sqlite3.IntegrityError:
        raise ConflictError(f"This product already has a dataset named '{name}'.") from None
    Storage(settings).ensure_dataset_dirs(product_id, dataset_id)
    logger.info("dataset created", extra={"dataset_id": dataset_id, "product_id": product_id})
    return repo.get(conn, dataset_id)


def update_dataset(conn, dataset_id: int, fields: dict, settings: Settings | None = None) -> dict:
    dataset = get_dataset(conn, dataset_id, settings)
    if "name" in fields and repo.name_taken(conn, dataset["product_id"], fields["name"], exclude_id=dataset_id):
        raise ConflictError(f"This product already has a dataset named '{fields['name']}'.")
    with conn:
        repo.update(conn, dataset_id, fields, utc_now_iso())
    return get_dataset(conn, dataset_id, settings)


def delete_dataset(conn, settings: Settings, dataset_id: int, force: bool = False) -> dict:
    """Delete a dataset. A dataset that still holds images needs ``force=True``.

    Filesystem datasets only remove their database registration record; original files on disk
    (e.g. ``dataset/tyre``) are never deleted.
    """
    dataset = get_dataset(conn, dataset_id, settings)
    jobs = repo.training_job_count(conn, dataset_id)
    if jobs:
        raise ConflictError(
            f"This dataset is used by {jobs} training job(s) and cannot be deleted.",
            code="dataset_in_use",
            details={"training_jobs": jobs},
        )
    if dataset.get("source_type") == "filesystem":
        with conn:
            repo.delete(conn, dataset_id)
        logger.info("filesystem dataset unregistered", extra={"dataset_id": dataset_id})
        return {"deleted_images": 0, "files_not_removed": []}

    images = image_repo.for_dataset(conn, dataset_id)
    if images and not force:
        raise ConflictError(
            f"This dataset contains {len(images)} image(s). Confirm deletion to remove the dataset and its images.",
            code="dataset_not_empty",
            details={"images": len(images)},
        )

    with conn:
        image_repo.delete_for_dataset(conn, dataset_id)
        repo.delete(conn, dataset_id)

    storage = Storage(settings)
    failed: list[str] = []
    for image in images:
        try:
            storage.resolve_raw(image["relative_path"]).unlink(missing_ok=True)
            storage.remove_thumbnails(image["product_id"], dataset_id, image["id"])
        except (OSError, ValueError):
            failed.append(image["stored_filename"])
            logger.error("could not remove image file", extra={"file": image["stored_filename"]})
    storage.remove_dataset_dirs_if_empty(dataset["product_id"], dataset_id)
    logger.info("dataset deleted", extra={"dataset_id": dataset_id, "images_removed": len(images) - len(failed)})
    return {"deleted_images": len(images) - len(failed), "files_not_removed": failed}
