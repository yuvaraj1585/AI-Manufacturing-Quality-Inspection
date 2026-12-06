"""Aggregate queries for dataset, model, and inspection statistics."""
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

    # Class distribution from DB annotations (OK/NG + defect category names)
    class_dist: dict[str, int] = {}
    ok_row = conn.execute(
        f"""
        SELECT COUNT(*) FROM image_annotation_sets s
        JOIN dataset_images i ON i.id = s.image_id
        {clause}{' AND ' if clause else ' WHERE '}s.result = 'OK'
        """,
        params,
    ).fetchone()
    if ok_row and ok_row[0]:
        class_dist["good"] = int(ok_row[0])

    ng_rows = conn.execute(
        f"""
        SELECT dc.name AS name, COUNT(DISTINCT i.id) AS n
        FROM image_annotations a
        JOIN image_annotation_sets s ON s.id = a.set_id
        JOIN dataset_images i ON i.id = s.image_id
        JOIN defect_categories dc ON dc.id = a.category_id
        {clause}{' AND ' if clause else ' WHERE '}s.result = 'NG'
        GROUP BY dc.name
        """,
        params,
    ).fetchall()
    for r in ng_rows:
        class_dist[r["name"]] = class_dist.get(r["name"], 0) + int(r["n"])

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
        "uploaded_images": n,
        "filesystem_images": 0,
        "total_size_bytes": totals["bytes"],
        "images_per_product": per_product,
        "images_per_dataset": per_dataset,
        "format_distribution": formats,
        "label_status_distribution": statuses,
        "split_distribution": {"train": 0, "val": 0, "test": 0},
        "class_distribution": class_dist,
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


def inspection_stats(conn, product_id: int | None = None) -> dict:
    clause = " WHERE ir.product_id = ?" if product_id is not None else ""
    params = [product_id] if product_id is not None else []
    summary_row = conn.execute(
        f"""
        SELECT COUNT(*) AS total,
               COALESCE(SUM(CASE WHEN ir.result = 'OK' THEN 1 ELSE 0 END), 0) AS ok_count,
               COALESCE(SUM(CASE WHEN ir.result = 'NG' THEN 1 ELSE 0 END), 0) AS ng_count
        FROM inspection_records ir{clause}
        """,
        params,
    ).fetchone()

    recent_rows = conn.execute(
        f"""
        SELECT ir.id, ir.product_id, p.name AS product_name, ir.result, ir.predicted_class,
               ir.confidence, ir.inspected_at, tm.name AS model_name, tm.version AS model_version
        FROM inspection_records ir
        JOIN products p ON p.id = ir.product_id
        LEFT JOIN trained_models tm ON tm.id = ir.trained_model_id
        {clause}
        ORDER BY ir.inspected_at DESC, ir.id DESC
        LIMIT 8
        """,
        params,
    ).fetchall()
    recent = []
    for r in recent_rows:
        item = dict(r)
        item["image_url"] = f"/api/inspections/{item['id']}/image"
        recent.append(item)

    trend_rows = conn.execute(
        f"""
        SELECT substr(ir.inspected_at, 1, 10) AS date,
               COUNT(*) AS total,
               COALESCE(SUM(CASE WHEN ir.result = 'OK' THEN 1 ELSE 0 END), 0) AS ok_count,
               COALESCE(SUM(CASE WHEN ir.result = 'NG' THEN 1 ELSE 0 END), 0) AS ng_count
        FROM inspection_records ir
        {clause}
        GROUP BY substr(ir.inspected_at, 1, 10)
        ORDER BY date ASC
        LIMIT 30
        """,
        params,
    ).fetchall()

    return {
        "inspection_summary": dict(summary_row) if summary_row else {"total": 0, "ok_count": 0, "ng_count": 0},
        "recent_inspections": recent,
        "inspection_trends": [dict(r) for r in trend_rows],
    }


def entity_counts(conn) -> dict:
    return {
        "products": conn.execute("SELECT COUNT(*) FROM products").fetchone()[0],
        "datasets": conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],
        "uploaded_datasets": conn.execute("SELECT COUNT(*) FROM datasets WHERE source_type != 'filesystem'").fetchone()[0],
        "filesystem_datasets": conn.execute("SELECT COUNT(*) FROM datasets WHERE source_type = 'filesystem'").fetchone()[0],
        "defect_categories": conn.execute("SELECT COUNT(*) FROM defect_categories").fetchone()[0],
        "trained_models": conn.execute("SELECT COUNT(*) FROM trained_models").fetchone()[0],
        "active_models": conn.execute("SELECT COUNT(*) FROM trained_models WHERE is_active = 1").fetchone()[0],
        "inspection_records": conn.execute("SELECT COUNT(*) FROM inspection_records").fetchone()[0],
    }
