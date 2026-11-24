"""Product and defect-category queries. Functions never commit; services own transactions."""
from __future__ import annotations

import sqlite3

_SELECT = """
SELECT p.*,
       (SELECT COUNT(*) FROM datasets d WHERE d.product_id = p.id)       AS dataset_count,
       (SELECT COUNT(*) FROM dataset_images i WHERE i.product_id = p.id) AS image_count
FROM products p
"""


def insert(conn: sqlite3.Connection, name: str, slug: str, description: str, now: str) -> int:
    cur = conn.execute(
        "INSERT INTO products (name, slug, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (name, slug, description, now, now),
    )
    return cur.lastrowid


def get(conn, product_id: int) -> dict | None:
    row = conn.execute(_SELECT + " WHERE p.id = ?", (product_id,)).fetchone()
    return dict(row) if row else None


def get_by_name(conn, name: str) -> dict | None:
    row = conn.execute("SELECT * FROM products WHERE name = ?", (name,)).fetchone()
    return dict(row) if row else None


def slug_exists(conn, slug: str) -> bool:
    return conn.execute("SELECT 1 FROM products WHERE slug = ?", (slug,)).fetchone() is not None


def list_all(conn) -> list[dict]:
    rows = conn.execute(_SELECT + " ORDER BY p.name COLLATE NOCASE").fetchall()
    return [dict(r) for r in rows]


def update(conn, product_id: int, fields: dict, now: str) -> None:
    allowed = {"name", "description"}
    cols = [c for c in fields if c in allowed]
    assignments = ", ".join(f"{c} = ?" for c in cols)
    conn.execute(
        f"UPDATE products SET {assignments}{', ' if cols else ''}updated_at = ? WHERE id = ?",
        (*[fields[c] for c in cols], now, product_id),
    )


def delete(conn, product_id: int) -> None:
    conn.execute("DELETE FROM products WHERE id = ?", (product_id,))


def dependency_counts(conn, product_id: int) -> dict[str, int]:
    tables = {
        "datasets": "datasets",
        "images": "dataset_images",
        "training_jobs": "training_jobs",
        "trained_models": "trained_models",
        "inspection_records": "inspection_records",
    }
    return {
        label: conn.execute(f"SELECT COUNT(*) FROM {table} WHERE product_id = ?", (product_id,)).fetchone()[0]
        for label, table in tables.items()
    }


# ---- defect categories -------------------------------------------------------------

def insert_category(conn, product_id: int, name: str, description: str, is_ok: bool, sort_order: int) -> int:
    cur = conn.execute(
        "INSERT INTO defect_categories (product_id, name, description, is_ok, sort_order) VALUES (?, ?, ?, ?, ?)",
        (product_id, name, description, 1 if is_ok else 0, sort_order),
    )
    return cur.lastrowid


def get_category(conn, category_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM defect_categories WHERE id = ?", (category_id,)).fetchone()
    return _category(row) if row else None


def list_categories(conn, product_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM defect_categories WHERE product_id = ? ORDER BY sort_order, id", (product_id,)
    ).fetchall()
    return [_category(r) for r in rows]


def next_category_order(conn, product_id: int) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(sort_order), 0) + 1 FROM defect_categories WHERE product_id = ?", (product_id,)
    ).fetchone()
    return row[0]


def _category(row) -> dict:
    data = dict(row)
    data["is_ok"] = bool(data["is_ok"])
    return data
