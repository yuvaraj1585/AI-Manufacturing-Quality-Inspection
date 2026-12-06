"""SQLite connection helper. All SQL lives in the ``backend.database`` package."""
from __future__ import annotations

import sqlite3
from pathlib import Path


def connect(db_path: Path) -> sqlite3.Connection:
    """Open a connection with foreign keys enforced and dict-like rows.

    ``check_same_thread=False`` is required because FastAPI may run a request's
    dependencies and endpoint on different worker threads. Each request gets its own
    connection, so connections are never shared between concurrent requests.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.Error:
        pass
    return conn
