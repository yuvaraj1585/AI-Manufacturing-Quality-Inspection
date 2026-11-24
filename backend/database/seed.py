"""Initial reference data: the oil-filter product and its defect categories.

Seeding runs once (tracked in ``app_meta``), so a product deleted later is not recreated.
No inspection, training or dataset rows are ever seeded.
"""
from __future__ import annotations

import sqlite3

from backend.utils import utc_now_iso

SEED_KEY = "seed_v1_done"

OIL_FILTER = {
    "name": "Automotive Oil Filter",
    "slug": "oil-filter",
    "description": "Spin-on automotive oil filter components inspected for surface, seal, print and crimp defects.",
}

OK_CATEGORY = ("OK (Good)", "Component passes inspection.")

DEFECT_CATEGORIES = [
    "Surface Scratches",
    "Dent/Deformation",
    "Missing Rubber Seal",
    "Printing Defect",
    "Ink Leakage",
    "Crimping Defect",
]


def add_default_ok_category(conn: sqlite3.Connection, product_id: int) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO defect_categories (product_id, name, description, is_ok, sort_order) "
        "VALUES (?, ?, ?, 1, 0)",
        (product_id, *OK_CATEGORY),
    )


def seed_initial_data(conn: sqlite3.Connection) -> None:
    if conn.execute("SELECT 1 FROM app_meta WHERE key = ?", (SEED_KEY,)).fetchone():
        return
    now = utc_now_iso()
    conn.execute(
        "INSERT OR IGNORE INTO products (name, slug, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (OIL_FILTER["name"], OIL_FILTER["slug"], OIL_FILTER["description"], now, now),
    )
    product_id = conn.execute(
        "SELECT id FROM products WHERE slug = ?", (OIL_FILTER["slug"],)
    ).fetchone()["id"]
    add_default_ok_category(conn, product_id)
    for order, name in enumerate(DEFECT_CATEGORIES, start=1):
        conn.execute(
            "INSERT OR IGNORE INTO defect_categories (product_id, name, is_ok, sort_order) VALUES (?, ?, 0, ?)",
            (product_id, name, order),
        )
    conn.execute("INSERT INTO app_meta (key, value) VALUES (?, ?)", (SEED_KEY, now))
