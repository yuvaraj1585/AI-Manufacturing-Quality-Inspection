"""Model management business rules.

Handles registration, lookup, validation, and activation of trained models.
This service owns database transactions; ``backend.database.trained_models``
only issues queries.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from backend.config import PROJECT_ROOT, Settings
from backend.database import products as product_repo
from backend.database import trained_models as model_repo
from backend.errors import ConflictError, NotFoundError, ValidationFailed

logger = logging.getLogger("app.model_service")


def _get_project_root(settings: Settings | None) -> Path:
    return settings.project_root if settings else PROJECT_ROOT


def _require_product(conn: sqlite3.Connection, product_id: int) -> dict:
    product = product_repo.get(conn, product_id)
    if not product:
        raise NotFoundError(f"Product {product_id} was not found.")
    return product


def _resolve_model_path(file_path: str, project_root: Path) -> Path:
    if not file_path or not file_path.strip():
        raise ValidationFailed("Model file_path must not be empty.", code="invalid_model_path")
    raw = Path(file_path.strip())
    return raw if raw.is_absolute() else (project_root / raw).resolve()


def _require_existing_model_file(file_path: str, project_root: Path) -> Path:
    resolved = _resolve_model_path(file_path, project_root)
    if not resolved.is_file():
        raise ValidationFailed(
            f"Model file was not found at '{resolved}'.",
            code="model_file_missing",
            details={"file_path": str(resolved)},
        )
    if resolved.stat().st_size <= 0:
        raise ValidationFailed(
            f"Model file at '{resolved}' is empty.",
            code="invalid_model_file",
            details={"file_path": str(resolved)},
        )
    return resolved


def _parse_metrics(metrics_json: str | None) -> dict[str, Any] | None:
    if not metrics_json:
        return None
    try:
        parsed = json.loads(metrics_json)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return None


def _serialize_metrics(metrics: dict[str, Any] | str | None) -> str | None:
    if metrics is None:
        return None
    if isinstance(metrics, dict):
        return json.dumps(metrics)
    if isinstance(metrics, str):
        stripped = metrics.strip()
        if not stripped:
            return None
        try:
            json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValidationFailed(
                f"metrics_json must be valid JSON: {exc.msg}.",
                code="invalid_metrics_json",
            ) from None
        return stripped
    raise ValidationFailed("metrics must be a JSON object or string.", code="invalid_metrics_json")


def _format_model(row: dict, project_root: Path) -> dict:
    from backend.services import evaluation_service

    resolved = _resolve_model_path(row["file_path"], project_root)
    data = dict(row)
    data["is_active"] = bool(data["is_active"])
    data["metrics"] = _parse_metrics(data.get("metrics_json"))
    data["file_exists"] = resolved.is_file()

    run_dir = evaluation_service.resolve_run_dir(row.get("file_path"))
    if run_dir is None and resolved.is_file():
        # Handle custom project_root in tests
        if resolved.name in ("best.pt", "last.pt") and resolved.parent.name == "weights" and resolved.parent.parent.name == "train":
            run_dir = resolved.parent.parent.parent

    val_summary = evaluation_service._extract_validation_summary(row, run_dir)
    eval_json = evaluation_service._read_json_file(run_dir / "evaluation" / "evaluation_results.json") if run_dir else None
    data["architecture"] = val_summary.get("architecture")
    data["val_accuracy"] = val_summary.get("val_accuracy")
    data["test_accuracy"] = float(eval_json["test_accuracy"]) if eval_json and isinstance(eval_json.get("test_accuracy"), (int, float)) else None
    data["macro_f1"] = float(eval_json["macro_f1"]) if eval_json and isinstance(eval_json.get("macro_f1"), (int, float)) else None
    data["has_test_evaluation"] = eval_json is not None
    data["has_training_curves"] = bool(run_dir and (run_dir / "train" / "results.csv").is_file())
    return data


def _next_version(conn: sqlite3.Connection, product_id: int, name: str) -> str:
    row = conn.execute(
        "SELECT MAX(CAST(version AS INTEGER)) FROM trained_models "
        "WHERE product_id = ? AND name = ?",
        (product_id, name),
    ).fetchone()
    current = row[0] if row and row[0] is not None else 0
    return str(current + 1)


def register_model(
    conn: sqlite3.Connection,
    product_id: int,
    name: str,
    file_path: str,
    *,
    version: str | None = None,
    metrics: dict[str, Any] | str | None = None,
    training_job_id: int | None = None,
    settings: Settings | None = None,
) -> dict:
    """Validate and register an existing trained model file (initially inactive)."""
    _require_product(conn, product_id)

    clean_name = (name or "").strip()
    if not clean_name:
        raise ValidationFailed("Model name must not be empty.", code="invalid_model_name")

    project_root = _get_project_root(settings)
    resolved_path = _require_existing_model_file(file_path, project_root)
    metrics_json = _serialize_metrics(metrics)

    if training_job_id is not None:
        job_row = conn.execute(
            "SELECT id, product_id FROM training_jobs WHERE id = ?",
            (training_job_id,),
        ).fetchone()
        if not job_row:
            raise NotFoundError(f"Training job {training_job_id} was not found.")
        if job_row["product_id"] != product_id:
            raise ValidationFailed(
                f"Training job {training_job_id} does not belong to product {product_id}.",
                code="training_job_product_mismatch",
            )

    clean_version = (version or "").strip() if version is not None else ""
    if version is not None and not clean_version:
        raise ValidationFailed("Model version must not be empty.", code="invalid_model_version")
    if not clean_version:
        clean_version = _next_version(conn, product_id, clean_name)

    try:
        with conn:
            model_id = model_repo.insert(
                conn,
                product_id=product_id,
                name=clean_name,
                version=clean_version,
                file_path=str(resolved_path),
                metrics_json=metrics_json,
                training_job_id=training_job_id,
            )
    except sqlite3.IntegrityError:
        raise ConflictError(
            f"Model '{clean_name}' version '{clean_version}' is already registered for product {product_id}.",
            code="model_already_exists",
        ) from None

    logger.info(
        "trained model registered",
        extra={"model_id": model_id, "product_id": product_id, "model_name": clean_name, "version": clean_version},
    )
    row = model_repo.get(conn, model_id)
    return _format_model(row, project_root)


def list_models(
    conn: sqlite3.Connection,
    product_id: int,
    *,
    settings: Settings | None = None,
) -> list[dict]:
    """List all registered models for a product, newest first."""
    _require_product(conn, product_id)
    project_root = _get_project_root(settings)
    rows = model_repo.list_for_product(conn, product_id)
    return [_format_model(row, project_root) for row in rows]


def get_model(
    conn: sqlite3.Connection,
    model_id: int,
    *,
    product_id: int | None = None,
    settings: Settings | None = None,
) -> dict:
    """Fetch a single model by id, optionally verifying it belongs to ``product_id``."""
    if product_id is not None:
        _require_product(conn, product_id)

    row = model_repo.get(conn, model_id)
    if not row:
        raise NotFoundError(f"Model {model_id} was not found.")
    if product_id is not None and row["product_id"] != product_id:
        raise NotFoundError(f"Model {model_id} was not found for product {product_id}.")

    return _format_model(row, _get_project_root(settings))


def get_active_model(
    conn: sqlite3.Connection,
    product_id: int,
    *,
    settings: Settings | None = None,
    required: bool = True,
) -> dict | None:
    """Return the active model for a product, or raise NotFoundError if none is active."""
    _require_product(conn, product_id)
    row = model_repo.get_active(conn, product_id)
    if not row:
        if required:
            raise NotFoundError(
                f"No active model is configured for product {product_id}.",
                code="no_active_model",
            )
        return None
    return _format_model(row, _get_project_root(settings))


def activate_model(
    conn: sqlite3.Connection,
    product_id: int,
    model_id: int,
    *,
    settings: Settings | None = None,
) -> dict:
    """Activate one model for a product, deactivating all others atomically."""
    _require_product(conn, product_id)
    row = model_repo.get(conn, model_id)
    if not row or row["product_id"] != product_id:
        raise NotFoundError(f"Model {model_id} was not found for product {product_id}.")

    project_root = _get_project_root(settings)
    _require_existing_model_file(row["file_path"], project_root)

    with conn:
        model_repo.deactivate_all(conn, product_id)
        model_repo.activate(conn, model_id, product_id)

    logger.info("trained model activated", extra={"model_id": model_id, "product_id": product_id})
    updated = model_repo.get(conn, model_id)
    return _format_model(updated, project_root)


def deactivate_model(
    conn: sqlite3.Connection,
    product_id: int,
    model_id: int,
    *,
    settings: Settings | None = None,
) -> dict:
    """Deactivate a trained model for its product."""
    _require_product(conn, product_id)
    row = model_repo.get(conn, model_id)
    if not row or row["product_id"] != product_id:
        raise NotFoundError(f"Model {model_id} was not found for product {product_id}.")

    with conn:
        conn.execute(
            "UPDATE trained_models SET is_active = 0 WHERE id = ? AND product_id = ?",
            (model_id, product_id),
        )

    logger.info("trained model deactivated", extra={"model_id": model_id, "product_id": product_id})
    updated = model_repo.get(conn, model_id)
    return _format_model(updated, _get_project_root(settings))
