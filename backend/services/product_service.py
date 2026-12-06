"""Product business rules."""
from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import BinaryIO

from backend.config import ALLOWED_FORMATS, Settings
from backend.database import datasets as dataset_repo
from backend.database import products as repo
from backend.database.seed import add_default_ok_category
from backend.errors import ConflictError, NotFoundError
from backend.services import filesystem_dataset_service as fs_service
from backend.services.image_validation import read_limited, validate_image
from backend.utils import clean_original_filename, slugify, utc_now_iso

logger = logging.getLogger("app.products")


def _enrich_product(conn, product: dict, settings: Settings | None = None) -> dict:
    data = dict(product)
    uploaded_count = int(data.get("uploaded_image_count") or data.get("image_count") or 0)
    fs_count = 0
    for ds in dataset_repo.list_all(conn, data["id"]):
        if ds.get("source_type") == "filesystem" and ds.get("source_path"):
            summary = fs_service.get_dataset_fs_summary(ds, settings)
            if summary and summary["exists"]:
                fs_count += int(summary["total_images"])
    data["uploaded_image_count"] = uploaded_count
    data["filesystem_image_count"] = fs_count
    data["image_count"] = uploaded_count + fs_count
    return data


def _require(conn, product_id: int, settings: Settings | None = None) -> dict:
    product = repo.get(conn, product_id)
    if not product:
        raise NotFoundError(f"Product {product_id} was not found.")
    return _enrich_product(conn, product, settings)


def get_product(conn, product_id: int, settings: Settings | None = None) -> dict:
    return _require(conn, product_id, settings)


def list_products(conn, search: str | None = None, settings: Settings | None = None) -> list[dict]:
    return [_enrich_product(conn, p, settings) for p in repo.list_all(conn, search=search)]


def create_product(
    conn,
    name: str,
    description: str = "",
    sku: str | None = None,
    image_url: str | None = None,
) -> dict:
    if repo.get_by_name(conn, name):
        raise ConflictError(f"A product named '{name}' already exists.")
    base = slugify(name)
    slug, n = base, 2
    while repo.slug_exists(conn, slug):
        slug, n = f"{base}-{n}", n + 1
    try:
        with conn:
            product_id = repo.insert(
                conn, name, slug, description, utc_now_iso(), sku=sku, image_url=image_url
            )
            add_default_ok_category(conn, product_id)
    except sqlite3.IntegrityError:
        raise ConflictError(f"A product named '{name}' already exists.") from None
    logger.info("product created", extra={"product_id": product_id})
    return _enrich_product(conn, repo.get(conn, product_id))


def update_product(conn, product_id: int, fields: dict) -> dict:
    _require(conn, product_id)
    if "name" in fields:
        existing = repo.get_by_name(conn, fields["name"])
        if existing and existing["id"] != product_id:
            raise ConflictError(f"A product named '{fields['name']}' already exists.")
    try:
        with conn:
            repo.update(conn, product_id, fields, utc_now_iso())
    except sqlite3.IntegrityError:
        raise ConflictError(f"A product named '{fields.get('name')}' already exists.") from None
    return _enrich_product(conn, repo.get(conn, product_id))


def delete_product(conn, product_id: int) -> None:
    """Delete a product only when nothing depends on it."""
    _require(conn, product_id)
    counts = repo.dependency_counts(conn, product_id)
    blocking = {k: v for k, v in counts.items() if v}
    if blocking:
        summary = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in blocking.items())
        raise ConflictError(
            f"This product still has {summary}. Remove them first so no data is lost.",
            code="product_in_use",
            details=blocking,
        )
    with conn:
        repo.delete(conn, product_id)
    logger.info("product deleted", extra={"product_id": product_id})


def list_categories(conn, product_id: int) -> list[dict]:
    _require(conn, product_id)
    return repo.list_categories(conn, product_id)


def create_category(conn, product_id: int, name: str, description: str, is_ok: bool) -> dict:
    _require(conn, product_id)
    try:
        with conn:
            category_id = repo.insert_category(
                conn, product_id, name, description, is_ok, repo.next_category_order(conn, product_id)
            )
    except sqlite3.IntegrityError:
        raise ConflictError(f"The category '{name}' already exists for this product.") from None
    return repo.get_category(conn, category_id)


def update_category(conn, product_id: int, category_id: int, fields: dict) -> dict:
    _require(conn, product_id)
    cat = repo.get_category(conn, category_id)
    if not cat or cat["product_id"] != product_id:
        raise NotFoundError(f"Category {category_id} was not found for product {product_id}.")
    try:
        with conn:
            repo.update_category(conn, category_id, fields)
    except sqlite3.IntegrityError:
        raise ConflictError(f"The category '{fields.get('name')}' already exists for this product.") from None
    return repo.get_category(conn, category_id)


def delete_category(conn, product_id: int, category_id: int, force: bool = False) -> None:
    _require(conn, product_id)
    cat = repo.get_category(conn, category_id)
    if not cat or cat["product_id"] != product_id:
        raise NotFoundError(f"Category {category_id} was not found for product {product_id}.")
    if cat["is_ok"]:
        raise ConflictError(
            "The default OK classification cannot be deleted.",
            code="cannot_delete_ok_category",
        )
    counts = repo.category_usage_counts(conn, category_id)
    if counts["annotations"] > 0 and not force:
        raise ConflictError(
            f"Category '{cat['name']}' is referenced by {counts['annotations']} bounding-box annotation(s). "
            "Pass force=true to remove the category and its annotations.",
            code="category_in_use",
            details=counts,
        )
    with conn:
        if force and counts["annotations"] > 0:
            repo.delete_category_annotations(conn, category_id)
        repo.delete_category(conn, category_id)
    logger.info("category deleted", extra={"product_id": product_id, "category_id": category_id, "force": force})


def save_product_image(
    conn,
    settings: Settings,
    product_id: int,
    filename: str | None,
    fileobj: BinaryIO,
) -> dict:
    _require(conn, product_id, settings)
    display_name = clean_original_filename(filename)
    raw_bytes = read_limited(fileobj, settings.max_upload_bytes, display_name)
    validated = validate_image(raw_bytes, display_name, settings)
    folder = settings.processed_dir / "products"
    folder.mkdir(parents=True, exist_ok=True)
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        old = folder / f"p{product_id}{ext}"
        if old.is_file():
            old.unlink(missing_ok=True)
    target = folder / f"p{product_id}{validated.extension}"
    target.write_bytes(validated.data)
    url = f"/api/products/{product_id}/image?v={int(time.time())}"
    with conn:
        repo.update(conn, product_id, {"image_url": url}, utc_now_iso())
    return _enrich_product(conn, repo.get(conn, product_id), settings)


def resolve_product_image(conn, settings: Settings, product_id: int) -> tuple[Path, str]:
    _require(conn, product_id, settings)
    folder = settings.processed_dir / "products"
    media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
    for ext, mime in media.items():
        candidate = folder / f"p{product_id}{ext}"
        if candidate.is_file():
            return candidate, mime
    raise NotFoundError(f"No uploaded image found for product {product_id}.")
