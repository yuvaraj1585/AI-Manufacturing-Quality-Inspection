"""Dataset queries."""
from __future__ import annotations

import sqlite3

_SELECT = """
SELECT d.*, p.name AS product_name,
       (SELECT COUNT(*) FROM dataset_images i WHERE i.dataset_id = d.id) AS image_count
FROM datasets d JOIN products p ON p.id = d.product_id
"""


def _row_to_dict(row) -> dict:
    d = dict(row)
    d["source_type"] = d.get("source_type") or "uploaded"
    d["is_read_only"] = bool(d.get("is_read_only"))
    return d


def insert(
    conn: sqlite3.Connection,
    product_id: int,
    name: str,
    description: str,
    now: str,
    *,
    source_type: str = "uploaded",
    source_path: str | None = None,
    is_read_only: bool = False,
) -> int:
    cur = conn.execute(
        "INSERT INTO datasets (product_id, name, description, source_type, source_path, is_read_only, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (product_id, name, description, source_type, source_path, 1 if is_read_only else 0, now, now),
    )
    return cur.lastrowid


def get(conn, dataset_id: int) -> dict | None:
    row = conn.execute(_SELECT + " WHERE d.id = ?", (dataset_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_all(conn, product_id: int | None = None) -> list[dict]:
    sql, params = _SELECT, []
    if product_id is not None:
        sql += " WHERE d.product_id = ?"
        params.append(product_id)
    sql += " ORDER BY p.name COLLATE NOCASE, d.name COLLATE NOCASE"
    return [_row_to_dict(r) for r in conn.execute(sql, params).fetchall()]


def name_taken(conn, product_id: int, name: str, exclude_id: int | None = None) -> bool:
    row = conn.execute(
        "SELECT 1 FROM datasets WHERE product_id = ? AND name = ? AND id != ?",
        (product_id, name, exclude_id or 0),
    ).fetchone()
    return row is not None


def update(conn, dataset_id: int, fields: dict, now: str) -> None:
    cols = [c for c in fields if c in {"name", "description"}]
    assignments = ", ".join(f"{c} = ?" for c in cols)
    conn.execute(
        f"UPDATE datasets SET {assignments}{', ' if cols else ''}updated_at = ? WHERE id = ?",
        (*[fields[c] for c in cols], now, dataset_id),
    )


def delete(conn, dataset_id: int) -> None:
    conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))


def training_job_count(conn, dataset_id: int) -> int:
    return conn.execute("SELECT COUNT(*) FROM training_jobs WHERE dataset_id = ?", (dataset_id,)).fetchone()[0]
