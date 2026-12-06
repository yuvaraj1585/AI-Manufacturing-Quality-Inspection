"""Inspection record database queries. Functions never commit; services own transactions."""
from __future__ import annotations

import sqlite3

_SELECT = """
SELECT ir.*,
       p.name  AS product_name,
       p.slug  AS product_slug,
       tm.name AS model_name,
       tm.version AS model_version,
       dc.name AS defect_category_name
FROM inspection_records ir
JOIN products p ON p.id = ir.product_id
LEFT JOIN trained_models tm ON tm.id = ir.trained_model_id
LEFT JOIN defect_categories dc ON dc.id = ir.defect_category_id
"""


def insert(
    conn: sqlite3.Connection,
    *,
    product_id: int,
    trained_model_id: int | None,
    image_path: str,
    result: str,
    defect_category_id: int | None,
    confidence: float | None,
    bbox_json: str | None,
    inspected_at: str,
    created_at: str,
    predicted_class: str | None = None,
    probabilities_json: str | None = None,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO inspection_records (
            product_id,
            trained_model_id,
            image_path,
            result,
            defect_category_id,
            confidence,
            predicted_class,
            probabilities_json,
            bbox_json,
            inspected_at,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            product_id,
            trained_model_id,
            image_path,
            result,
            defect_category_id,
            confidence,
            predicted_class,
            probabilities_json,
            bbox_json,
            inspected_at,
            created_at,
        ),
    )
    return cur.lastrowid


def get(conn: sqlite3.Connection, inspection_id: int) -> dict | None:
    row = conn.execute(_SELECT + " WHERE ir.id = ?", (inspection_id,)).fetchone()
    return dict(row) if row else None


_INSPECTION_SORTS = {
    "newest": "ir.inspected_at DESC, ir.id DESC",
    "oldest": "ir.inspected_at ASC, ir.id ASC",
    "confidence_desc": "COALESCE(ir.confidence, -1) DESC, ir.id DESC",
    "confidence_asc": "COALESCE(ir.confidence, 2) ASC, ir.id DESC",
}


def list_records(
    conn: sqlite3.Connection,
    *,
    product_id: int | None = None,
    result: str | None = None,
    model_id: int | None = None,
    search: str | None = None,
    sort: str = "newest",
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict], int]:
    where: list[str] = []
    params: list = []
    if product_id is not None:
        where.append("ir.product_id = ?")
        params.append(product_id)
    if result is not None:
        where.append("ir.result = ?")
        params.append(result)
    if model_id is not None:
        where.append("ir.trained_model_id = ?")
        params.append(model_id)
    if search and search.strip():
        term = f"%{search.strip()}%"
        where.append(
            "(p.name LIKE ? OR COALESCE(ir.predicted_class, '') LIKE ? OR "
            "COALESCE(dc.name, '') LIKE ? OR COALESCE(tm.name, '') LIKE ? OR ir.image_path LIKE ?)"
        )
        params.extend([term, term, term, term, term])

    clause = (" WHERE " + " AND ".join(where)) if where else ""
    total = conn.execute(
        f"""
        SELECT COUNT(*)
        FROM inspection_records ir
        JOIN products p ON p.id = ir.product_id
        LEFT JOIN trained_models tm ON tm.id = ir.trained_model_id
        LEFT JOIN defect_categories dc ON dc.id = ir.defect_category_id
        {clause}
        """,
        params,
    ).fetchone()[0]

    order_by = _INSPECTION_SORTS.get(sort, _INSPECTION_SORTS["newest"])
    rows = conn.execute(
        _SELECT + f"{clause} ORDER BY {order_by} LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()
    return [dict(r) for r in rows], total


def summary(conn: sqlite3.Connection, *, product_id: int | None = None) -> dict:
    clause = " WHERE product_id = ?" if product_id is not None else ""
    params = [product_id] if product_id is not None else []
    row = conn.execute(
        f"""
        SELECT COUNT(*) AS total,
               COALESCE(SUM(CASE WHEN result = 'OK' THEN 1 ELSE 0 END), 0) AS ok_count,
               COALESCE(SUM(CASE WHEN result = 'NG' THEN 1 ELSE 0 END), 0) AS ng_count
        FROM inspection_records{clause}
        """,
        params,
    ).fetchone()
    return dict(row) if row else {"total": 0, "ok_count": 0, "ng_count": 0}
