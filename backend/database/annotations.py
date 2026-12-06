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


def get_for_dataset(conn, dataset_id: int) -> list[dict]:
    """Retrieve all annotation sets and their bounding boxes for a dataset in two queries."""
    set_rows = conn.execute(
        """SELECT s.id, s.image_id, s.result, s.created_at, s.updated_at
           FROM image_annotation_sets s
           JOIN dataset_images i ON i.id = s.image_id
           WHERE i.dataset_id = ?
           ORDER BY s.image_id""",
        (dataset_id,),
    ).fetchall()
    if not set_rows:
        return []

    sets_by_id: dict[int, dict] = {}
    ordered_sets: list[dict] = []
    for row in set_rows:
        item = dict(row)
        item["annotations"] = []
        sets_by_id[item["id"]] = item
        ordered_sets.append(item)

    box_rows = conn.execute(
        """SELECT a.id, a.set_id, a.category_id, c.name AS category_name,
                  a.x, a.y, a.width, a.height
           FROM image_annotations a
           JOIN image_annotation_sets s ON s.id = a.set_id
           JOIN dataset_images i ON i.id = s.image_id
           LEFT JOIN defect_categories c ON c.id = a.category_id
           WHERE i.dataset_id = ?
           ORDER BY a.set_id, a.id""",
        (dataset_id,),
    ).fetchall()
    for box in box_rows:
        box_dict = dict(box)
        set_id = box_dict.pop("set_id")
        if set_id in sets_by_id:
            sets_by_id[set_id]["annotations"].append(box_dict)

    return ordered_sets
