"""Training job database queries. Functions never commit; services own transactions."""
from __future__ import annotations

import sqlite3

_JOB_SELECT = """
SELECT tj.*,
       d.name AS raw_dataset_name,
       (SELECT tm.id FROM trained_models tm WHERE tm.training_job_id = tj.id ORDER BY tm.id DESC LIMIT 1) AS model_id,
       (SELECT tm.metrics_json FROM trained_models tm WHERE tm.training_job_id = tj.id ORDER BY tm.id DESC LIMIT 1) AS model_metrics_json
FROM training_jobs tj
LEFT JOIN datasets d ON d.id = tj.dataset_id
"""


def insert(
    conn: sqlite3.Connection,
    *,
    product_id: int,
    dataset_id: int,
    architecture: str,
    parameters_json: str,
    progress_json: str | None,
    current_stage: str,
    total_epochs: int,
    now: str,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO training_jobs (
            product_id,
            dataset_id,
            status,
            architecture,
            parameters_json,
            progress_json,
            current_stage,
            current_epoch,
            total_epochs,
            progress_pct,
            created_at,
            updated_at
        )
        VALUES (?, ?, 'pending', ?, ?, ?, ?, 0, ?, 0.0, ?, ?)
        """,
        (
            product_id,
            dataset_id,
            architecture,
            parameters_json,
            progress_json,
            current_stage,
            total_epochs,
            now,
            now,
        ),
    )
    return cur.lastrowid


def get(conn: sqlite3.Connection, job_id: int) -> dict | None:
    row = conn.execute(_JOB_SELECT + " WHERE tj.id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def list_jobs(conn: sqlite3.Connection, product_id: int | None = None) -> list[dict]:
    if product_id is not None:
        rows = conn.execute(
            _JOB_SELECT + " WHERE tj.product_id = ? ORDER BY tj.id DESC",
            (product_id,),
        ).fetchall()
    else:
        rows = conn.execute(_JOB_SELECT + " ORDER BY tj.id DESC").fetchall()
    return [dict(r) for r in rows]


def find_active_for_product(conn: sqlite3.Connection, product_id: int) -> dict | None:
    row = conn.execute(
        "SELECT id, status FROM training_jobs WHERE product_id = ? AND status IN ('pending', 'running') LIMIT 1",
        (product_id,),
    ).fetchone()
    return dict(row) if row else None


def list_unfinished(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT id, progress_json FROM training_jobs WHERE status IN ('pending', 'running')"
    ).fetchall()
    return [dict(r) for r in rows]


def update_status(
    conn: sqlite3.Connection,
    job_id: int,
    status: str,
    *,
    now: str,
    error_message: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    progress_json: str | None = None,
    metrics_json: str | None = None,
    run_dir: str | None = None,
    best_model_path: str | None = None,
    duration_seconds: float | None = None,
    current_stage: str | None = None,
    current_epoch: int | None = None,
    total_epochs: int | None = None,
    progress_pct: float | None = None,
    train_loss: float | None = None,
    val_loss: float | None = None,
    val_accuracy: float | None = None,
) -> None:
    conn.execute(
        """
        UPDATE training_jobs
        SET status = ?,
            error_message = ?,
            started_at = COALESCE(?, started_at),
            finished_at = ?,
            progress_json = COALESCE(?, progress_json),
            metrics_json = COALESCE(?, metrics_json),
            run_dir = COALESCE(?, run_dir),
            best_model_path = COALESCE(?, best_model_path),
            duration_seconds = COALESCE(?, duration_seconds),
            current_stage = COALESCE(?, current_stage),
            current_epoch = COALESCE(?, current_epoch),
            total_epochs = COALESCE(?, total_epochs),
            progress_pct = COALESCE(?, progress_pct),
            train_loss = COALESCE(?, train_loss),
            val_loss = COALESCE(?, val_loss),
            val_accuracy = COALESCE(?, val_accuracy),
            updated_at = ?
        WHERE id = ?
        """,
        (
            status,
            error_message,
            started_at,
            finished_at,
            progress_json,
            metrics_json,
            run_dir,
            best_model_path,
            duration_seconds,
            current_stage,
            current_epoch,
            total_epochs,
            progress_pct,
            train_loss,
            val_loss,
            val_accuracy,
            now,
            job_id,
        ),
    )


def update_progress(
    conn: sqlite3.Connection,
    job_id: int,
    *,
    now: str,
    progress_json: str,
    current_stage: str | None = None,
    current_epoch: int | None = None,
    total_epochs: int | None = None,
    progress_pct: float | None = None,
    train_loss: float | None = None,
    val_loss: float | None = None,
    val_accuracy: float | None = None,
) -> None:
    conn.execute(
        """
        UPDATE training_jobs
        SET progress_json = ?,
            current_stage = COALESCE(?, current_stage),
            current_epoch = COALESCE(?, current_epoch),
            total_epochs = COALESCE(?, total_epochs),
            progress_pct = COALESCE(?, progress_pct),
            train_loss = COALESCE(?, train_loss),
            val_loss = COALESCE(?, val_loss),
            val_accuracy = COALESCE(?, val_accuracy),
            updated_at = ?
        WHERE id = ?
        """,
        (
            progress_json,
            current_stage,
            current_epoch,
            total_epochs,
            progress_pct,
            train_loss,
            val_loss,
            val_accuracy,
            now,
            job_id,
        ),
    )
