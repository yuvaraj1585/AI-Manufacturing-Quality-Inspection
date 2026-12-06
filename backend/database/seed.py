"""Initial reference data helpers.

No default product is seeded on fresh installations so users start with an empty state
and can dynamically create any manufactured product with its own defect categories.
"""
from __future__ import annotations

import sqlite3

OK_CATEGORY = ("OK (Good)", "Component passes inspection.")


def add_default_ok_category(conn: sqlite3.Connection, product_id: int) -> None:
    """Create the default OK classification for a newly created product."""
    conn.execute(
        "INSERT OR IGNORE INTO defect_categories (product_id, name, description, is_ok, sort_order) "
        "VALUES (?, ?, ?, 1, 0)",
        (product_id, *OK_CATEGORY),
    )


def seed_initial_data(conn: sqlite3.Connection) -> None:
    """No-op: fresh installations start with no pre-seeded products."""
    return None
