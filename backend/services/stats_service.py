"""Dataset statistics."""
from __future__ import annotations

from backend.database import datasets as dataset_repo
from backend.database import products as product_repo
from backend.database import stats as repo
from backend.errors import NotFoundError


def get_stats(conn, product_id: int | None = None, dataset_id: int | None = None) -> dict:
    if product_id is not None and not product_repo.get(conn, product_id):
        raise NotFoundError(f"Product {product_id} was not found.")
    if dataset_id is not None:
        dataset = dataset_repo.get(conn, dataset_id)
        if not dataset:
            raise NotFoundError(f"Dataset {dataset_id} was not found.")
        if product_id is not None and dataset["product_id"] != product_id:
            raise NotFoundError(f"Dataset {dataset_id} does not belong to product {product_id}.")
    stats = repo.compute(conn, product_id, dataset_id)
    stats.update(repo.entity_counts(conn) if product_id is None and dataset_id is None else {})
    stats["scope"] = {"product_id": product_id, "dataset_id": dataset_id}
    return stats
