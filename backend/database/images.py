"""Image metadata queries."""
from __future__ import annotations

import sqlite3

SORTS = {
    "newest": "i.uploaded_at DESC, i.id DESC",
    "oldest": "i.uploaded_at ASC, i.id ASC",
    "name": "i.original_filename COLLATE NOCASE ASC, i.id ASC",
    "size": "i.file_size DESC, i.id DESC",
}

_COLUMNS = (
    "dataset_id, product_id, original_filename, stored_filename, relative_path, file_size, "
    "width, height, format, sha256, sample_id, label_status, uploaded_at, updated_at"
)


def insert(conn: sqlite3.Connection, record: dict) -> int:
    values = [record[c.strip()] for c in _COLUMNS.split(",")]
    placeholders = ", ".join("?" for _ in values)
    cur = conn.execute(f"INSERT INTO dataset_images ({_COLUMNS}) VALUES ({placeholders})", values)
    return cur.lastrowid


def get(conn, image_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM dataset_images WHERE id = ?", (image_id,)).fetchone()
    return dict(row) if row else None


def delete(conn, image_id: int) -> None:
    conn.execute("DELETE FROM dataset_images WHERE id = ?", (image_id,))


def delete_for_dataset(conn, dataset_id: int) -> None:
    conn.execute("DELETE FROM dataset_images WHERE dataset_id = ?", (dataset_id,))


def update(conn, image_id: int, fields: dict, now: str) -> None:
    cols = [c for c in fields if c in {"label_status", "sample_id"}]
    assignments = ", ".join(f"{c} = ?" for c in cols)
    conn.execute(
        f"UPDATE dataset_images SET {assignments}{', ' if cols else ''}updated_at = ? WHERE id = ?",
        (*[fields[c] for c in cols], now, image_id),
    )


def find_duplicate(conn, dataset_id: int, sha256: str) -> int | None:
    row = conn.execute(
        "SELECT id FROM dataset_images WHERE dataset_id = ? AND sha256 = ? ORDER BY id LIMIT 1",
        (dataset_id, sha256),
    ).fetchone()
    return row["id"] if row else None


def for_dataset(conn, dataset_id: int) -> list[dict]:
    rows = conn.execute("SELECT * FROM dataset_images WHERE dataset_id = ? ORDER BY id", (dataset_id,)).fetchall()
    return [dict(r) for r in rows]


def search(
    conn,
    *,
    product_id: int | None = None,
    dataset_id: int | None = None,
    label_status: str | None = None,
    image_format: str | None = None,
    text: str | None = None,
    sort: str = "newest",
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict], int]:
    where, params = [], []
    if product_id is not None:
        where.append("i.product_id = ?")
        params.append(product_id)
    if dataset_id is not None:
        where.append("i.dataset_id = ?")
        params.append(dataset_id)
    if label_status:
        where.append("i.label_status = ?")
        params.append(label_status)
    if image_format:
        where.append("i.format = ?")
        params.append(image_format)
    if text:
        escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        where.append("(i.original_filename LIKE ? ESCAPE '\\' OR i.sample_id LIKE ? ESCAPE '\\')")
        params.extend([f"%{escaped}%"] * 2)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    total = conn.execute(f"SELECT COUNT(*) FROM dataset_images i{clause}", params).fetchone()[0]
    rows = conn.execute(
        f"SELECT i.* FROM dataset_images i{clause} ORDER BY {SORTS.get(sort, SORTS['newest'])} LIMIT ? OFFSET ?",
        (*params, limit, offset),
    ).fetchall()
    return [dict(r) for r in rows], total
