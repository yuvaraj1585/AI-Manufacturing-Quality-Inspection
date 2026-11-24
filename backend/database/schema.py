"""Database schema and initialisation."""
from __future__ import annotations

import logging
import sqlite3

from backend.database.seed import seed_initial_data

logger = logging.getLogger("app.database")

SCHEMA_VERSION = 1

_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ','now')"

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS app_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK (length(trim(name)) > 0),
    slug        TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL DEFAULT ({_NOW}),
    updated_at  TEXT NOT NULL DEFAULT ({_NOW})
);

CREATE TABLE IF NOT EXISTS datasets (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id  INTEGER NOT NULL REFERENCES products(id) ON DELETE RESTRICT,
    name        TEXT NOT NULL COLLATE NOCASE CHECK (length(trim(name)) > 0),
    description TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL DEFAULT ({_NOW}),
    updated_at  TEXT NOT NULL DEFAULT ({_NOW}),
    UNIQUE (product_id, name)
);

CREATE TABLE IF NOT EXISTS defect_categories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id  INTEGER NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    name        TEXT NOT NULL COLLATE NOCASE CHECK (length(trim(name)) > 0),
    description TEXT NOT NULL DEFAULT '',
    is_ok       INTEGER NOT NULL DEFAULT 0 CHECK (is_ok IN (0, 1)),
    sort_order  INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT ({_NOW}),
    UNIQUE (product_id, name)
);

CREATE TABLE IF NOT EXISTS dataset_images (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id        INTEGER NOT NULL REFERENCES datasets(id) ON DELETE RESTRICT,
    product_id        INTEGER NOT NULL REFERENCES products(id) ON DELETE RESTRICT,
    original_filename TEXT NOT NULL,
    stored_filename   TEXT NOT NULL UNIQUE,
    relative_path     TEXT NOT NULL UNIQUE,
    file_size         INTEGER NOT NULL CHECK (file_size > 0),
    width             INTEGER NOT NULL CHECK (width > 0),
    height            INTEGER NOT NULL CHECK (height > 0),
    format            TEXT NOT NULL CHECK (format IN ('JPEG', 'PNG', 'WEBP')),
    sha256            TEXT NOT NULL,
    sample_id         TEXT,
    label_status      TEXT NOT NULL DEFAULT 'unlabelled'
                      CHECK (label_status IN ('unlabelled', 'labelled', 'needs_review')),
    uploaded_at       TEXT NOT NULL DEFAULT ({_NOW}),
    updated_at        TEXT NOT NULL DEFAULT ({_NOW})
);
CREATE INDEX IF NOT EXISTS idx_images_dataset ON dataset_images(dataset_id);
CREATE INDEX IF NOT EXISTS idx_images_product ON dataset_images(product_id);
CREATE INDEX IF NOT EXISTS idx_images_status  ON dataset_images(label_status);
CREATE INDEX IF NOT EXISTS idx_images_sha256  ON dataset_images(sha256);
CREATE INDEX IF NOT EXISTS idx_images_sample  ON dataset_images(sample_id);

CREATE TABLE IF NOT EXISTS training_jobs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id       INTEGER NOT NULL REFERENCES products(id) ON DELETE RESTRICT,
    dataset_id       INTEGER NOT NULL REFERENCES datasets(id) ON DELETE RESTRICT,
    status           TEXT NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')),
    architecture     TEXT,
    parameters_json  TEXT,
    error_message    TEXT,
    started_at       TEXT,
    finished_at      TEXT,
    created_at       TEXT NOT NULL DEFAULT ({_NOW}),
    updated_at       TEXT NOT NULL DEFAULT ({_NOW})
);

CREATE TABLE IF NOT EXISTS trained_models (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id      INTEGER NOT NULL REFERENCES products(id) ON DELETE RESTRICT,
    training_job_id INTEGER REFERENCES training_jobs(id) ON DELETE SET NULL,
    name            TEXT NOT NULL,
    version         TEXT NOT NULL DEFAULT '1',
    file_path       TEXT NOT NULL,
    metrics_json    TEXT,
    is_active       INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0, 1)),
    created_at      TEXT NOT NULL DEFAULT ({_NOW}),
    UNIQUE (product_id, name, version)
);

CREATE TABLE IF NOT EXISTS inspection_records (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id         INTEGER NOT NULL REFERENCES products(id) ON DELETE RESTRICT,
    trained_model_id   INTEGER REFERENCES trained_models(id) ON DELETE SET NULL,
    image_path         TEXT NOT NULL,
    result             TEXT NOT NULL CHECK (result IN ('OK', 'NG')),
    defect_category_id INTEGER REFERENCES defect_categories(id) ON DELETE SET NULL,
    confidence         REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    bbox_json          TEXT,
    inspected_at       TEXT NOT NULL DEFAULT ({_NOW}),
    created_at         TEXT NOT NULL DEFAULT ({_NOW})
);
CREATE INDEX IF NOT EXISTS idx_inspections_product ON inspection_records(product_id);
"""

TABLES = (
    "products",
    "datasets",
    "dataset_images",
    "defect_categories",
    "training_jobs",
    "trained_models",
    "inspection_records",
)


def initialize_database(conn: sqlite3.Connection) -> None:
    """Create tables (idempotent) and seed the initial data exactly once."""
    conn.executescript(SCHEMA_SQL)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.execute("PRAGMA foreign_keys = ON")
    with conn:
        seed_initial_data(conn)
    logger.info("database ready", extra={"schema_version": SCHEMA_VERSION})
