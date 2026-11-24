"""Product business rules."""
from __future__ import annotations

import logging
import sqlite3

from backend.database import products as repo
from backend.database.seed import add_default_ok_category
from backend.errors import ConflictError, NotFoundError
from backend.utils import slugify, utc_now_iso

logger = logging.getLogger("app.products")


def _require(conn, product_id: int) -> dict:
    product = repo.get(conn, product_id)
    if not product:
        raise NotFoundError(f"Product {product_id} was not found.")
    return product


def get_product(conn, product_id: int) -> dict:
    return _require(conn, product_id)


def list_products(conn) -> list[dict]:
    return repo.list_all(conn)


def create_product(conn, name: str, description: str = "") -> dict:
    if repo.get_by_name(conn, name):
        raise ConflictError(f"A product named '{name}' already exists.")
    base = slugify(name)
    slug, n = base, 2
    while repo.slug_exists(conn, slug):
        slug, n = f"{base}-{n}", n + 1
    try:
        with conn:
            product_id = repo.insert(conn, name, slug, description, utc_now_iso())
            add_default_ok_category(conn, product_id)
    except sqlite3.IntegrityError:
        raise ConflictError(f"A product named '{name}' already exists.") from None
    logger.info("product created", extra={"product_id": product_id})
    return repo.get(conn, product_id)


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
    return repo.get(conn, product_id)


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
