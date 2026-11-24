"""Dataset business rules."""
from __future__ import annotations

import logging
import sqlite3

from backend.config import Settings
from backend.database import datasets as repo
from backend.database import images as image_repo
from backend.database import products as product_repo
from backend.errors import ConflictError, NotFoundError
from backend.services.storage import Storage
from backend.utils import utc_now_iso

logger = logging.getLogger("app.datasets")


def get_dataset(conn, dataset_id: int) -> dict:
    dataset = repo.get(conn, dataset_id)
    if not dataset:
        raise NotFoundError(f"Dataset {dataset_id} was not found.")
    return dataset


def list_datasets(conn, product_id: int | None = None) -> list[dict]:
    if product_id is not None and not product_repo.get(conn, product_id):
        raise NotFoundError(f"Product {product_id} was not found.")
    return repo.list_all(conn, product_id)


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


def update_dataset(conn, dataset_id: int, fields: dict) -> dict:
    dataset = get_dataset(conn, dataset_id)
    if "name" in fields and repo.name_taken(conn, dataset["product_id"], fields["name"], exclude_id=dataset_id):
        raise ConflictError(f"This product already has a dataset named '{fields['name']}'.")
    with conn:
        repo.update(conn, dataset_id, fields, utc_now_iso())
    return repo.get(conn, dataset_id)


def delete_dataset(conn, settings: Settings, dataset_id: int, force: bool = False) -> dict:
    """Delete a dataset. A dataset that still holds images needs ``force=True``.

    Database rows are removed in one transaction first; the files are removed afterwards.
    Any file that cannot be removed is reported (and can be found by the consistency check)
    rather than silently leaving the database and disk disagreeing.
    """
    dataset = get_dataset(conn, dataset_id)
    jobs = repo.training_job_count(conn, dataset_id)
    if jobs:
        raise ConflictError(
            f"This dataset is used by {jobs} training job(s) and cannot be deleted.",
            code="dataset_in_use",
            details={"training_jobs": jobs},
        )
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
