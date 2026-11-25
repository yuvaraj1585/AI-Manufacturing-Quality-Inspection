"""Persistence helpers for human-created image annotations."""
from __future__ import annotations


def get_for_image(conn, image_id: int) -> dict | None:
    row = conn.execute(
        "SELECT id, image_id, result, created_at, updated_at FROM image_annotation_sets WHERE image_id = ?",
        (image_id,),
    ).fetchone()
    if not row:
        return None
    data = dict(row)
    boxes = conn.execute(
        """SELECT a.id, a.category_id, c.name AS category_name,
                  a.x, a.y, a.width, a.height
           FROM image_annotations a
           JOIN defect_categories c ON c.id = a.category_id
           WHERE a.set_id = ? ORDER BY a.id""",
        (data["id"],),
    ).fetchall()
    data["annotations"] = [dict(box) for box in boxes]
    return data


def create_set(conn, image_id: int, result: str, now: str) -> int:
    cur = conn.execute(
        "INSERT INTO image_annotation_sets (image_id, result, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (image_id, result, now, now),
    )
    return cur.lastrowid


def update_set(conn, set_id: int, result: str, now: str) -> None:
    conn.execute(
        "UPDATE image_annotation_sets SET result = ?, updated_at = ? WHERE id = ?",
        (result, now, set_id),
    )


def delete_boxes(conn, set_id: int) -> None:
    conn.execute("DELETE FROM image_annotations WHERE set_id = ?", (set_id,))


def insert_box(conn, set_id: int, box: dict) -> None:
    conn.execute(
        """INSERT INTO image_annotations (set_id, category_id, x, y, width, height)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (set_id, box["category_id"], box["x"], box["y"], box["width"], box["height"]),
    )
