"""YOLO classification prediction and quality inspection service.

Loads the active trained model for a product, validates incoming images,
runs classification inference, maps model classes to OK / NG, and persists
results in ``inspection_records``.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, BinaryIO

from backend.config import PROJECT_ROOT, Settings
from backend.database import inspections as inspection_repo
from backend.database import products as product_repo
from backend.errors import AppError, NotFoundError, StorageError, ValidationFailed
from backend.services import model_service
from backend.services.image_validation import read_limited, validate_image
from backend.utils import clean_original_filename, utc_now_iso

logger = logging.getLogger("app.prediction_service")

OK_CLASS_ALIASES = frozenset(
    {"good", "ok", "ok (good)", "pass", "normal", "clean", "no_defect", "no-defect", "healthy"}
)
NG_CLASS_ALIASES = frozenset(
    {"defective", "defect", "ng", "fail", "bad", "damaged", "faulty", "anomaly"}
)

_model_cache_lock = threading.Lock()
_model_cache: dict[tuple[str, int], Any] = {}
_MAX_CACHED_MODELS = 8


def _get_yolo_model(weights_path: Path):
    """Load and cache a YOLO model keyed by (resolved_path, mtime_ns)."""
    if not weights_path.is_file():
        raise ValidationFailed(
            f"Active model file was not found at '{weights_path}'.",
            code="model_file_missing",
            details={"file_path": str(weights_path)},
        )

    stat = weights_path.stat()
    cache_key = (str(weights_path.resolve()), stat.st_mtime_ns)
    with _model_cache_lock:
        cached = _model_cache.get(cache_key)
        if cached is not None:
            return cached

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise AppError(
            "Ultralytics is not installed in the active Python environment.",
            code="dependency_missing",
        ) from exc

    try:
        loaded = YOLO(str(weights_path))
    except Exception as exc:
        raise ValidationFailed(
            f"Failed to load YOLO model from '{weights_path}': {exc}",
            code="model_load_failed",
        ) from None

    with _model_cache_lock:
        if len(_model_cache) >= _MAX_CACHED_MODELS:
            oldest_key = next(iter(_model_cache))
            _model_cache.pop(oldest_key, None)
        _model_cache[cache_key] = loaded
    return loaded


def _extract_class_names(yolo_model, result_obj) -> dict[int, str]:
    raw_names = getattr(result_obj, "names", None) or getattr(yolo_model, "names", None) or {}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    return {}


def _resolve_model_file(file_path: str, project_root: Path) -> Path:
    p = Path(file_path)
    return p if p.is_absolute() else (project_root / p).resolve()


def _map_prediction_to_outcome(
    conn: sqlite3.Connection,
    product_id: int,
    predicted_class: str,
) -> tuple[str, int | None, str | None]:
    """Map a model class label to ('OK' | 'NG', defect_category_id, defect_category_name)."""
    normalized = predicted_class.strip().lower()
    categories = product_repo.list_categories(conn, product_id)

    for cat in categories:
        if cat["name"].strip().lower() == normalized:
            if cat["is_ok"]:
                return "OK", None, None
            return "NG", cat["id"], cat["name"]

    if normalized in OK_CLASS_ALIASES:
        return "OK", None, None

    # For generic defect labels (e.g. "defective"), match a similarly named non-OK category if present.
    if normalized in NG_CLASS_ALIASES:
        for cat in categories:
            if not cat["is_ok"] and cat["name"].strip().lower() in NG_CLASS_ALIASES:
                return "NG", cat["id"], cat["name"]

    return "NG", None, None


def predict_on_file(weights_path: Path, image_path: Path) -> dict[str, Any]:
    """Run YOLO classification inference on an image file on disk."""
    if not image_path.is_file():
        raise NotFoundError(f"Image file '{image_path}' was not found.")

    yolo_model = _get_yolo_model(weights_path)
    try:
        results = yolo_model.predict(source=str(image_path), verbose=False)
    except Exception as exc:
        raise ValidationFailed(
            f"Model prediction failed: {exc}",
            code="prediction_failed",
        ) from None

    if not results:
        raise ValidationFailed("Model returned no prediction output.", code="prediction_empty")

    res = results[0]
    probs = getattr(res, "probs", None)
    if probs is None:
        raise ValidationFailed(
            "Loaded model did not return classification probabilities. Ensure it is a YOLO classification model.",
            code="unsupported_model_task",
        )

    names = _extract_class_names(yolo_model, res)
    top1_idx = int(probs.top1)
    predicted_class = names.get(top1_idx, str(top1_idx))
    confidence = round(min(max(float(probs.top1conf), 0.0), 1.0), 6)

    class_probabilities: dict[str, float] = {}
    data_tensor = getattr(probs, "data", None)
    if data_tensor is not None:
        for idx, score in enumerate(data_tensor.tolist()):
            label = names.get(idx, str(idx))
            class_probabilities[label] = round(min(max(float(score), 0.0), 1.0), 6)

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": class_probabilities,
        "class_names": [names[i] for i in sorted(names)],
    }


def _save_inspection_image(settings: Settings, product_id: int, extension: str, data: bytes) -> tuple[Path, str]:
    target_dir = settings.inspection_results_dir / f"p{product_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        path = target_dir / f"{uuid.uuid4().hex}{extension}"
        try:
            with open(path, "xb") as handle:
                handle.write(data)
            rel_path = path.relative_to(settings.inspection_results_dir).as_posix()
            return path, rel_path
        except FileExistsError:
            continue
        except OSError as exc:
            path.unlink(missing_ok=True)
            raise StorageError("Could not store the inspection image on disk.") from exc
    raise StorageError("Could not generate a unique inspection image filename.")


def _to_public_record(
    record: dict,
    *,
    predicted_class: str | None = None,
    probabilities: dict[str, float] | None = None,
) -> dict:
    data = dict(record)
    raw_probs = data.pop("probabilities_json", None)
    data["image_url"] = f"/api/inspections/{record['id']}/image"
    if predicted_class is not None:
        data["predicted_class"] = predicted_class
    if probabilities is not None:
        data["probabilities"] = probabilities
    elif raw_probs:
        try:
            parsed = json.loads(raw_probs)
            if isinstance(parsed, dict):
                data["probabilities"] = parsed
        except (json.JSONDecodeError, TypeError):
            pass
    return data


def inspect_uploaded_image(
    conn: sqlite3.Connection,
    settings: Settings,
    product_id: int,
    filename: str | None,
    fileobj: BinaryIO,
) -> dict:
    """Validate an uploaded image, classify it using the product's active model, and save the record."""
    active_model = model_service.get_active_model(conn, product_id, settings=settings, required=True)
    project_root = settings.project_root if settings else PROJECT_ROOT
    weights_path = _resolve_model_file(active_model["file_path"], project_root)
    if not weights_path.is_file():
        raise ValidationFailed(
            f"Active model file was not found at '{weights_path}'.",
            code="model_file_missing",
            details={"file_path": str(weights_path)},
        )

    display_name = clean_original_filename(filename)
    raw_bytes = read_limited(fileobj, settings.max_upload_bytes, display_name)
    validated = validate_image(raw_bytes, display_name, settings)

    saved_path, relative_path = _save_inspection_image(settings, product_id, validated.extension, validated.data)
    try:
        prediction = predict_on_file(weights_path, saved_path)
        outcome, defect_category_id, defect_category_name = _map_prediction_to_outcome(
            conn, product_id, prediction["predicted_class"]
        )
        probs_json = (
            json.dumps(prediction["probabilities"])
            if prediction.get("probabilities") is not None
            else None
        )
        now = utc_now_iso()
        with conn:
            record_id = inspection_repo.insert(
                conn,
                product_id=product_id,
                trained_model_id=active_model["id"],
                image_path=relative_path,
                result=outcome,
                defect_category_id=defect_category_id,
                confidence=prediction["confidence"],
                predicted_class=prediction["predicted_class"],
                probabilities_json=probs_json,
                bbox_json=None,
                inspected_at=now,
                created_at=now,
            )
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise

    record = inspection_repo.get(conn, record_id)
    if record and defect_category_name and not record.get("defect_category_name"):
        record["defect_category_name"] = defect_category_name

    logger.info(
        "inspection completed",
        extra={
            "inspection_id": record_id,
            "product_id": product_id,
            "model_id": active_model["id"],
            "result": outcome,
            "confidence": prediction["confidence"],
        },
    )
    return _to_public_record(
        record,
        predicted_class=prediction["predicted_class"],
        probabilities=prediction["probabilities"],
    )


def get_inspection(conn: sqlite3.Connection, inspection_id: int) -> dict:
    record = inspection_repo.get(conn, inspection_id)
    if not record:
        raise NotFoundError(f"Inspection record {inspection_id} was not found.")
    return _to_public_record(record)


def list_inspections(
    conn: sqlite3.Connection,
    *,
    product_id: int | None = None,
    result: str | None = None,
    model_id: int | None = None,
    search: str | None = None,
    sort: str = "newest",
    limit: int = 50,
    offset: int = 0,
) -> dict:
    if product_id is not None and not product_repo.get(conn, product_id):
        raise NotFoundError(f"Product {product_id} was not found.")
    items, total = inspection_repo.list_records(
        conn,
        product_id=product_id,
        result=result,
        model_id=model_id,
        search=search,
        sort=sort,
        limit=limit,
        offset=offset,
    )
    summary = inspection_repo.summary(conn, product_id=product_id)
    return {
        "items": [_to_public_record(item) for item in items],
        "total": total,
        "limit": limit,
        "offset": offset,
        "summary": summary,
    }


def resolve_inspection_image_path(
    conn: sqlite3.Connection,
    settings: Settings,
    inspection_id: int,
) -> Path:
    record = inspection_repo.get(conn, inspection_id)
    if not record:
        raise NotFoundError(f"Inspection record {inspection_id} was not found.")

    raw_path = Path(record["image_path"])
    if raw_path.is_absolute():
        candidate = raw_path.resolve()
    else:
        base = settings.inspection_results_dir.resolve()
        candidate = (base / raw_path).resolve()
        if base != candidate and base not in candidate.parents:
            raise ValidationFailed("Invalid inspection image path.", code="invalid_image_path")

    if not candidate.is_file():
        raise NotFoundError(f"Image file for inspection {inspection_id} was not found on disk.")
    return candidate
