
"""Trained model database queries."""
from __future__ import annotations

import sqlite3

def insert(
    conn: sqlite3.Connection,
    product_id: int,
    name: str,
    version: str,
    file_path: str,
    metrics_json: str | None = None,
    training_job_id: int | None = None,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO trained_models (
            product_id,
            training_job_id,
            name,
            version,
            file_path,
            metrics_json,
            is_active
        )
        VALUES (?, ?, ?, ?, ?, ?, 0)
        """,
        (
            product_id,
            training_job_id,
            name,
            version,
            file_path,
            metrics_json,
        ),
    )
    return cur.lastrowid

def get(conn: sqlite3.Connection, model_id: int) -> dict | None:
    row = conn.execute(
        "SELECT * FROM trained_models WHERE id = ?",
        (model_id,),
    ).fetchone()
    return dict(row) if row else None

def list_for_product(conn: sqlite3.Connection, product_id: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT * FROM trained_models
        WHERE product_id = ?
        ORDER BY created_at DESC, id DESC
        """,
        (product_id,),
    ).fetchall()
    return [dict(row) for row in rows]

def get_active(conn: sqlite3.Connection, product_id: int) -> dict | None:
    row = conn.execute(
        """
        SELECT * FROM trained_models
        WHERE product_id = ? AND is_active = 1
        LIMIT 1
        """,
        (product_id,),
    ).fetchone()
    return dict(row) if row else None

def deactivate_all(conn: sqlite3.Connection, product_id: int) -> None:
    conn.execute(
        "UPDATE trained_models SET is_active = 0 WHERE product_id = ?",
        (product_id,),
    )

def activate(conn: sqlite3.Connection, model_id: int, product_id: int) -> None:
    conn.execute(
        """
        UPDATE trained_models
        SET is_active = 1
        WHERE id = ? AND product_id = ?
        """,
        (model_id, product_id),
    )