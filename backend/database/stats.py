"""Aggregate queries for dataset statistics."""
from __future__ import annotations

LABEL_STATUSES = ("unlabelled", "labelled", "needs_review")


def _scope(product_id: int | None, dataset_id: int | None) -> tuple[str, list]:
    where, params = [], []
    if product_id is not None:
        where.append("i.product_id = ?")
        params.append(product_id)
    if dataset_id is not None:
        where.append("i.dataset_id = ?")
        params.append(dataset_id)
    return ((" WHERE " + " AND ".join(where)) if where else ""), params


def compute(conn, product_id: int | None = None, dataset_id: int | None = None) -> dict:
    clause, params = _scope(product_id, dataset_id)

    totals = conn.execute(
        f"SELECT COUNT(*) AS n, COALESCE(SUM(i.file_size), 0) AS bytes, "
        f"MIN(i.width) AS min_w, MAX(i.width) AS max_w, AVG(i.width) AS avg_w, "
        f"MIN(i.height) AS min_h, MAX(i.height) AS max_h, AVG(i.height) AS avg_h "
        f"FROM dataset_images i{clause}",
        params,
    ).fetchone()

    formats = {
        r["format"]: r["n"]
        for r in conn.execute(
            f"SELECT i.format AS format, COUNT(*) AS n FROM dataset_images i{clause} GROUP BY i.format ORDER BY n DESC",
            params,
        )
    }
    statuses = {s: 0 for s in LABEL_STATUSES}
    for r in conn.execute(
        f"SELECT i.label_status AS s, COUNT(*) AS n FROM dataset_images i{clause} GROUP BY i.label_status", params
    ):
        statuses[r["s"]] = r["n"]

    resolutions = [
        dict(r)
        for r in conn.execute(
            f"SELECT i.width AS width, i.height AS height, COUNT(*) AS count FROM dataset_images i{clause} "
            f"GROUP BY i.width, i.height ORDER BY count DESC, i.width DESC LIMIT 10",
            params,
        )
    ]

    # Per-product / per-dataset counts include empty entries (LEFT JOIN) within the scope.
    prod_where, prod_params = "", []
    if product_id is not None:
        prod_where, prod_params = " WHERE p.id = ?", [product_id]
    elif dataset_id is not None:
        prod_where, prod_params = " WHERE p.id = (SELECT product_id FROM datasets WHERE id = ?)", [dataset_id]
    per_product = [
        dict(r)
        for r in conn.execute(
            "SELECT p.id AS product_id, p.name AS product_name, COUNT(i.id) AS image_count "
            "FROM products p LEFT JOIN dataset_images i ON i.product_id = p.id"
            + (" AND i.dataset_id = ?" if dataset_id is not None else "")
            + prod_where
            + " GROUP BY p.id ORDER BY p.name COLLATE NOCASE",
            ([dataset_id] if dataset_id is not None else []) + prod_params,
        )
    ]

    ds_where, ds_params = [], []
    if product_id is not None:
        ds_where.append("d.product_id = ?")
        ds_params.append(product_id)
    if dataset_id is not None:
        ds_where.append("d.id = ?")
        ds_params.append(dataset_id)
    per_dataset = [
        dict(r)
        for r in conn.execute(
            "SELECT d.id AS dataset_id, d.name AS dataset_name, d.product_id AS product_id, p.name AS product_name, "
            "COUNT(i.id) AS image_count FROM datasets d JOIN products p ON p.id = d.product_id "
            "LEFT JOIN dataset_images i ON i.dataset_id = d.id"
            + ((" WHERE " + " AND ".join(ds_where)) if ds_where else "")
            + " GROUP BY d.id ORDER BY p.name COLLATE NOCASE, d.name COLLATE NOCASE",
            ds_params,
        )
    ]

    n = totals["n"]
    return {
        "total_images": n,
        "total_size_bytes": totals["bytes"],
        "images_per_product": per_product,
        "images_per_dataset": per_dataset,
        "format_distribution": formats,
        "label_status_distribution": statuses,
        "dimensions": {
            "min_width": totals["min_w"],
            "max_width": totals["max_w"],
            "avg_width": round(totals["avg_w"], 1) if n else None,
            "min_height": totals["min_h"],
            "max_height": totals["max_h"],
            "avg_height": round(totals["avg_h"], 1) if n else None,
            "common_resolutions": resolutions,
        },
    }


def entity_counts(conn) -> dict:
    return {
        "products": conn.execute("SELECT COUNT(*) FROM products").fetchone()[0],
        "datasets": conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],
    }
