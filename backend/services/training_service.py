"""Training job orchestration service.

Manages the lifecycle of training jobs:
 - Create a job (pending → running → completed / failed).
 - Run training in a background thread so the API never blocks.
 - Persist live epoch progress, stage, losses, accuracy, and logs in SQLite.
 - Reconcile interrupted jobs after backend restarts.
 - Register valid best.pt weights in trained_models (inactive by default).

This service owns transactions; the database layer only issues queries.
"""
from __future__ import annotations

import inspect
import json
import logging
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.database import products as product_repo
from backend.database import training_jobs as job_repo
from backend.errors import ConflictError, NotFoundError, ValidationFailed
from backend.services import classification_dataset_service, model_service
from backend.training.train_classifier import (
    TrainingConfig,
    TrainingResult,
    resolve_training_device,
    run_training,
    validate_dataset,
)
from backend.utils import utc_now_iso

logger = logging.getLogger("app.training_service")

_EPOCH_LINE_RE = re.compile(r"Epoch\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# In-memory job tracker (thread-safe)
# ---------------------------------------------------------------------------

@dataclass
class _JobState:
    """Live state of a background training job."""

    job_id: int
    product_id: int
    status: str = "pending"
    current_stage: str = "queued"
    current_epoch: int = 0
    total_epochs: int = 0
    progress_pct: float = 0.0
    train_loss: float | None = None
    val_loss: float | None = None
    val_accuracy: float | None = None
    progress_messages: list[str] = field(default_factory=list)
    result: TrainingResult | None = None
    thread: threading.Thread | None = None


_jobs_lock = threading.Lock()
_jobs: dict[int, _JobState] = {}


def _parse_json_safe(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return fallback


def _extract_val_accuracy(metrics: dict[str, Any] | None) -> float | None:
    if not isinstance(metrics, dict):
        return None
    for key in (
        "metrics/accuracy_top1",
        "metrics/accuracy_top1(B)",
        "metrics_accuracy_top1",
        "top1_accuracy",
        "top1",
    ):
        val = metrics.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _enrich_job(row: dict, state: _JobState | None) -> dict:
    job = dict(row)
    raw_ds_name = job.pop("raw_dataset_name", None)
    model_metrics_raw = job.pop("model_metrics_json", None)

    if raw_ds_name and raw_ds_name.startswith("__training__"):
        slug = raw_ds_name.removeprefix("__training__")
        job["dataset_name"] = f"Prepared folder (dataset/{slug})"
    else:
        job["dataset_name"] = raw_ds_name

    params = _parse_json_safe(job.get("parameters_json"), {})
    if isinstance(params, dict):
        job["label_mode"] = params.get("label_mode")
        job["device"] = params.get("resolved_device") or params.get("device") or "auto"
        if job.get("total_epochs") is None and isinstance(params.get("epochs"), int):
            job["total_epochs"] = params["epochs"]
    else:
        job["label_mode"] = None
        job["device"] = "auto"

    persisted_progress = _parse_json_safe(job.get("progress_json"), [])
    if not isinstance(persisted_progress, list):
        persisted_progress = []

    persisted_metrics = _parse_json_safe(job.get("metrics_json") or model_metrics_raw, None)
    if persisted_metrics is not None and not isinstance(persisted_metrics, dict):
        persisted_metrics = None

    if state:
        job["live_status"] = state.status
        job["progress_messages"] = list(state.progress_messages)
        job["current_stage"] = state.current_stage
        job["current_epoch"] = state.current_epoch
        job["total_epochs"] = state.total_epochs or job.get("total_epochs")
        job["progress_pct"] = state.progress_pct
        job["train_loss"] = state.train_loss if state.train_loss is not None else job.get("train_loss")
        job["val_loss"] = state.val_loss if state.val_loss is not None else job.get("val_loss")
        job["val_accuracy"] = state.val_accuracy if state.val_accuracy is not None else job.get("val_accuracy")

        if state.result:
            job["metrics"] = state.result.metrics or persisted_metrics
            job["run_dir"] = state.result.run_dir or job.get("run_dir")
            job["best_model_path"] = state.result.best_model_path or job.get("best_model_path")
            job["duration_seconds"] = state.result.duration_seconds or job.get("duration_seconds")
            job["result_summary"] = {
                "metrics": state.result.metrics,
                "run_dir": state.result.run_dir,
                "best_model_path": state.result.best_model_path,
                "duration_seconds": state.result.duration_seconds,
            }
        else:
            job["metrics"] = persisted_metrics
    else:
        job["live_status"] = job["status"]
        job["progress_messages"] = persisted_progress
        job["metrics"] = persisted_metrics
        if not job.get("current_stage"):
            job["current_stage"] = job["status"]
        if job["status"] == "completed":
            if job.get("progress_pct") is None:
                job["progress_pct"] = 100.0
            if job.get("val_accuracy") is None and persisted_metrics:
                job["val_accuracy"] = _extract_val_accuracy(persisted_metrics)
            if job.get("train_loss") is None and persisted_metrics and isinstance(persisted_metrics.get("train_loss"), (int, float)):
                job["train_loss"] = float(persisted_metrics["train_loss"])
            if job.get("val_loss") is None and persisted_metrics and isinstance(persisted_metrics.get("val_loss"), (int, float)):
                job["val_loss"] = float(persisted_metrics["val_loss"])
            job["result_summary"] = {
                "best_model_path": job.get("best_model_path") or "",
                "run_dir": job.get("run_dir") or "",
                "metrics": persisted_metrics or {},
                "duration_seconds": job.get("duration_seconds"),
            }

    return job


def reconcile_interrupted_jobs(conn: sqlite3.Connection) -> int:
    """Mark any stale pending/running jobs with no live worker thread as interrupted on startup."""
    rows = job_repo.list_unfinished(conn)
    with _jobs_lock:
        active_ids = set(_jobs.keys())

    reconciled = 0
    now = utc_now_iso()
    msg = "[INTERRUPTED] Training job was interrupted by a backend restart before completion."
    with conn:
        for row in rows:
            if row["id"] in active_ids:
                continue
            messages = _parse_json_safe(row["progress_json"], [])
            if not isinstance(messages, list):
                messages = []
            if not messages or messages[-1] != msg:
                messages.append(msg)
            job_repo.update_status(
                conn,
                row["id"],
                "failed",
                now=now,
                error_message="Training job was interrupted by a backend restart before completion.",
                finished_at=now,
                progress_json=json.dumps(messages),
                current_stage="interrupted",
            )
            reconciled += 1
    if reconciled:
        logger.warning("marked %d interrupted training job(s) as failed after restart", reconciled)
    return reconciled


# ---------------------------------------------------------------------------
# Public service API
# ---------------------------------------------------------------------------

def create_training_job(
    conn: sqlite3.Connection,
    settings: Settings,
    product_id: int,
    *,
    dataset_id: int | None = None,
    dataset_dir: str | None = None,
    label_mode: str = "auto",
    model_name: str = "yolov8n-cls",
    image_size: int = 224,
    epochs: int = 50,
    batch_size: int = 16,
    patience: int = 10,
    device: str = "",
    lr0: float = 0.01,
    seed: int = 42,
) -> dict:
    """Validate configuration and dataset, create a persistent job, and train in the background."""
    product = product_repo.get(conn, product_id)
    if not product:
        raise NotFoundError(f"Product {product_id} was not found.")

    if dataset_id is not None and dataset_dir:
        raise ValidationFailed("Provide either dataset_id or dataset_dir, not both.")

    slug = product["slug"]

    preliminary_cfg = TrainingConfig(
        product_slug=slug,
        dataset_dir="__pending__",
        model_name=model_name,
        image_size=image_size,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        device=device,
        lr0=lr0,
        seed=seed,
    )
    cfg_errors = preliminary_cfg.validate()
    if cfg_errors:
        raise ValidationFailed(
            "Invalid training configuration: " + "; ".join(cfg_errors),
            details={"errors": cfg_errors},
        )

    try:
        resolved_device, device_note = resolve_training_device(device)
    except ValueError as exc:
        raise ValidationFailed(str(exc), code="invalid_device") from None

    running = job_repo.find_active_for_product(conn, product_id)
    if running:
        raise ConflictError(
            f"Product {product_id} already has an active training job (id={running['id']}).",
            code="training_job_active",
        )

    initial_messages: list[str] = []
    extra_params: dict[str, Any] = {"resolved_device": resolved_device}

    if dataset_id is not None:
        from backend.database import datasets as dataset_repo
        from backend.services import filesystem_dataset_service as fs_service

        selected_ds = dataset_repo.get(conn, dataset_id)
        if not selected_ds:
            raise NotFoundError(f"Dataset {dataset_id} was not found.")
        if selected_ds["product_id"] != product_id:
            raise ValidationFailed(
                f"Dataset {dataset_id} belongs to product {selected_ds['product_id']}, not product {product_id}.",
                code="dataset_product_mismatch",
            )
        if selected_ds.get("source_type") == "filesystem" and selected_ds.get("source_path"):
            ds_path = fs_service.resolve_dataset_path(selected_ds["source_path"], settings)
            ds_check = validate_dataset(ds_path)
            if not ds_check.valid:
                raise ValidationFailed(
                    "Dataset validation failed: " + "; ".join(ds_check.errors),
                    details={"errors": ds_check.errors, "warnings": ds_check.warnings},
                )
            resolved_dataset_id = dataset_id
            extra_params.update({
                "source_dataset_id": dataset_id,
                "dataset_dir": str(ds_path),
                "class_names": ds_check.class_names,
            })
            initial_messages.append(
                f"[0/5] Queued training on filesystem dataset '{selected_ds['name']}' ({device_note})."
            )
        else:
            prep_dir, prep_report = classification_dataset_service.prepare_classification_dataset(
                conn,
                settings,
                product_id,
                dataset_id,
                label_mode=label_mode,  # type: ignore[arg-type]
                seed=seed,
            )
            ds_path = prep_dir
            resolved_dataset_id = dataset_id
            extra_params.update({
                "source_dataset_id": dataset_id,
                "label_mode": prep_report["resolved_label_mode"],
                "class_names": prep_report["class_names"],
            })
            initial_messages.append(
                f"[0/5] Queued training from dataset #{dataset_id} "
                f"(mode={prep_report['resolved_label_mode']}, classes={prep_report['class_names']}; {device_note})."
            )
    else:
        from backend.services import filesystem_dataset_service as fs_service

        ds_path = Path(dataset_dir) if dataset_dir else (settings.project_root / "dataset" / slug)
        ds_check = validate_dataset(ds_path)
        if not ds_check.valid:
            raise ValidationFailed(
                "Dataset validation failed: " + "; ".join(ds_check.errors),
                details={"errors": ds_check.errors, "warnings": ds_check.warnings},
            )
        extra_params["class_names"] = ds_check.class_names

        canonical = fs_service.canonical_source_path(ds_path, settings)
        ds_row = conn.execute(
            """
            SELECT id FROM datasets
            WHERE product_id = ?
              AND ((source_type = 'filesystem' AND source_path = ?) OR name = ?)
            ORDER BY id LIMIT 1
            """,
            (product_id, canonical, f"__training__{slug}"),
        ).fetchone()
        if ds_row:
            resolved_dataset_id = ds_row[0]
        else:
            now = utc_now_iso()
            clean_name = f"{product['name']} ({canonical})"
            cur = conn.execute(
                "INSERT INTO datasets (product_id, name, description, source_type, source_path, is_read_only, created_at, updated_at) "
                "VALUES (?, ?, ?, 'filesystem', ?, 1, ?, ?)",
                (
                    product_id,
                    clean_name,
                    f"Filesystem dataset at {canonical}",
                    canonical,
                    now,
                    now,
                ),
            )
            resolved_dataset_id = cur.lastrowid

        initial_messages.append(
            f"[0/5] Queued training on '{ds_path}' ({device_note})."
        )

    config = TrainingConfig(
        product_slug=slug,
        dataset_dir=str(ds_path),
        model_name=model_name,
        image_size=image_size,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        device=device,
        lr0=lr0,
        seed=seed,
    )
    params_payload = {**config.to_dict(), **extra_params}

    with _jobs_lock:
        now = utc_now_iso()
        with conn:
            job_id = job_repo.insert(
                conn,
                product_id=product_id,
                dataset_id=resolved_dataset_id,
                architecture=config.model_name,
                parameters_json=json.dumps(params_payload),
                progress_json=json.dumps(initial_messages),
                current_stage="queued",
                total_epochs=config.epochs,
                now=now,
            )
            job_repo.update_status(
                conn,
                job_id,
                "running",
                now=now,
                started_at=now,
                current_stage="starting",
            )

        state = _JobState(
            job_id=job_id,
            product_id=product_id,
            status="running",
            current_stage="starting",
            current_epoch=0,
            total_epochs=config.epochs,
            progress_pct=0.0,
            progress_messages=list(initial_messages),
        )
        _jobs[job_id] = state

    db_path = settings.database_path

    def _run() -> None:
        _do_background_training(job_id, product_id, config, settings, db_path)

    t = threading.Thread(target=_run, name=f"training-job-{job_id}", daemon=True)
    state.thread = t
    t.start()

    logger.info("training job started", extra={"job_id": job_id, "product_id": product_id})
    return _enrich_job(job_repo.get(conn, job_id), state)


def _flush_progress_to_db(db_path: Path, state: _JobState) -> None:
    from backend.database.connection import connect

    try:
        pconn = connect(db_path)
        try:
            with pconn:
                job_repo.update_progress(
                    pconn,
                    state.job_id,
                    now=utc_now_iso(),
                    progress_json=json.dumps(list(state.progress_messages)),
                    current_stage=state.current_stage,
                    current_epoch=state.current_epoch,
                    total_epochs=state.total_epochs,
                    progress_pct=state.progress_pct,
                    train_loss=state.train_loss,
                    val_loss=state.val_loss,
                    val_accuracy=state.val_accuracy,
                )
        finally:
            pconn.close()
    except Exception:
        logger.debug("could not flush progress log for job %d", state.job_id, exc_info=True)


def _do_background_training(
    job_id: int,
    product_id: int,
    config: TrainingConfig,
    settings: Settings,
    db_path: Path,
) -> None:
    """Runs in a background thread. Owns its own DB connection."""
    from backend.database.connection import connect

    state = _jobs.get(job_id)

    def _on_event(fields: dict[str, Any]) -> None:
        if not state:
            return
        if fields.get("current_stage"):
            state.current_stage = str(fields["current_stage"])
        if fields.get("current_epoch") is not None:
            state.current_epoch = int(fields["current_epoch"])
        if fields.get("total_epochs") is not None:
            state.total_epochs = int(fields["total_epochs"])
        if fields.get("progress_pct") is not None:
            state.progress_pct = float(fields["progress_pct"])
        if fields.get("train_loss") is not None:
            state.train_loss = float(fields["train_loss"])
        if fields.get("val_loss") is not None:
            state.val_loss = float(fields["val_loss"])
        if fields.get("val_accuracy") is not None:
            state.val_accuracy = float(fields["val_accuracy"])
        _flush_progress_to_db(db_path, state)

    def _progress(msg: str) -> None:
        if not state:
            return
        state.progress_messages.append(msg)
        # Fallback regex parse if a runner emits Epoch X/Y without event_callback
        m = _EPOCH_LINE_RE.search(msg)
        if m and "batch" not in msg.lower():
            cur_ep = int(m.group(1))
            tot_ep = max(1, int(m.group(2)))
            state.current_stage = "training"
            state.current_epoch = min(cur_ep, tot_ep)
            state.total_epochs = tot_ep
            state.progress_pct = round(min(100.0, (state.current_epoch / tot_ep) * 100.0), 1)
        _flush_progress_to_db(db_path, state)

    result: TrainingResult | None = None
    try:
        run_kwargs: dict[str, Any] = {
            "settings": settings,
            "progress_callback": _progress,
        }
        try:
            target_fn = getattr(run_training, "side_effect", None)
            sig = inspect.signature(target_fn if callable(target_fn) else run_training)
            if "event_callback" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                run_kwargs["event_callback"] = _on_event
        except (TypeError, ValueError):
            pass

        result = run_training(config, **run_kwargs)
    except BaseException as exc:
        result = TrainingResult(
            status="failed",
            error_message=f"Unhandled error: {exc.__class__.__name__}: {exc}",
            finished_at=utc_now_iso(),
        )
        logger.exception("training job %d crashed", job_id)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            # Still persist failure below before exiting thread
            pass

    if not isinstance(result, TrainingResult):
        logger.error(
            "training job %d returned invalid result type %s",
            job_id,
            type(result).__name__,
        )
        result = TrainingResult(
            status="failed",
            error_message=f"Training runner returned an invalid result ({type(result).__name__}).",
            finished_at=utc_now_iso(),
        )

    if result.status == "completed":
        weights_path = Path(result.best_model_path) if result.best_model_path else None
        weights_ok = bool(weights_path and weights_path.is_file() and weights_path.stat().st_size > 0)
        if not weights_ok:
            result = TrainingResult(
                status="failed",
                run_dir=result.run_dir,
                metrics=result.metrics,
                class_names=result.class_names,
                duration_seconds=result.duration_seconds,
                error_message="Training finished but the model weights file was missing or empty.",
                config=result.config,
                started_at=result.started_at,
                finished_at=result.finished_at or utc_now_iso(),
            )
            _progress(f"[ERROR] {result.error_message}")

    final_progress = list(state.progress_messages) if state else []
    metrics_json = json.dumps(result.metrics) if result.metrics else None
    final_stage = "completed" if result.status == "completed" else "failed"
    final_val_acc = _extract_val_accuracy(result.metrics)
    if final_val_acc is None and state:
        final_val_acc = state.val_accuracy
    final_train_loss = (
        float(result.metrics["train_loss"])
        if isinstance(result.metrics, dict) and isinstance(result.metrics.get("train_loss"), (int, float))
        else (state.train_loss if state else None)
    )
    final_val_loss = (
        float(result.metrics["val_loss"])
        if isinstance(result.metrics, dict) and isinstance(result.metrics.get("val_loss"), (int, float))
        else (state.val_loss if state else None)
    )
    final_epochs_done = (
        int(result.metrics["epochs_completed"])
        if isinstance(result.metrics, dict) and isinstance(result.metrics.get("epochs_completed"), (int, float))
        else (state.current_epoch if state else None)
    )
    final_pct = 100.0 if result.status == "completed" else (state.progress_pct if state else None)

    conn = connect(db_path)
    try:
        now = utc_now_iso()
        with conn:
            job_repo.update_status(
                conn,
                job_id,
                result.status,
                now=now,
                error_message=result.error_message or None,
                started_at=result.started_at or None,
                finished_at=result.finished_at or now,
                progress_json=json.dumps(final_progress),
                metrics_json=metrics_json,
                run_dir=result.run_dir or None,
                best_model_path=result.best_model_path or None,
                duration_seconds=result.duration_seconds if result.duration_seconds else None,
                current_stage=final_stage,
                current_epoch=final_epochs_done,
                total_epochs=config.epochs,
                progress_pct=final_pct,
                train_loss=final_train_loss,
                val_loss=final_val_loss,
                val_accuracy=final_val_acc,
            )

        if result.status == "completed" and result.best_model_path:
            model_name = f"{config.product_slug}-{config.model_name}"
            model_service.register_model(
                conn,
                product_id,
                model_name,
                result.best_model_path,
                metrics=result.metrics,
                training_job_id=job_id,
                settings=settings,
            )
    except Exception as exc:
        logger.exception("failed to persist training results for job %d: %s", job_id, exc)
    finally:
        conn.close()

    if state:
        state.status = result.status
        state.current_stage = final_stage
        if final_epochs_done is not None:
            state.current_epoch = final_epochs_done
        if final_pct is not None:
            state.progress_pct = final_pct
        state.train_loss = final_train_loss
        state.val_loss = final_val_loss
        state.val_accuracy = final_val_acc
        state.result = result

    logger.info(
        "training job finished",
        extra={
            "job_id": job_id,
            "status": result.status,
            "duration": result.duration_seconds,
        },
    )


def get_training_job(conn: sqlite3.Connection, job_id: int) -> dict:
    """Get a training job by id, enriched with live or persisted progress."""
    job = job_repo.get(conn, job_id)
    if not job:
        raise NotFoundError(f"Training job {job_id} was not found.")

    with _jobs_lock:
        state = _jobs.get(job_id)

    return _enrich_job(job, state)


def list_training_jobs(
    conn: sqlite3.Connection,
    product_id: int | None = None,
) -> list[dict]:
    """List training jobs, optionally filtered by product."""
    if product_id is not None:
        product = product_repo.get(conn, product_id)
        if not product:
            raise NotFoundError(f"Product {product_id} was not found.")

    jobs = job_repo.list_jobs(conn, product_id)
    with _jobs_lock:
        return [_enrich_job(job, _jobs.get(job["id"])) for job in jobs]


def get_training_metrics(conn: sqlite3.Connection, job_id: int) -> dict:
    """Get detailed metrics for a training job."""
    job = job_repo.get(conn, job_id)
    if not job:
        raise NotFoundError(f"Training job {job_id} was not found.")

    with _jobs_lock:
        state = _jobs.get(job_id)

    if job["status"] not in ("completed", "failed"):
        if state and state.result:
            return {
                "job_id": job_id,
                "status": state.status,
                "metrics": state.result.metrics,
                "class_names": state.result.class_names,
                "duration_seconds": state.result.duration_seconds,
            }
        return {
            "job_id": job_id,
            "status": job["status"],
            "metrics": {},
            "message": "Training is still in progress or has not started.",
        }

    metrics = _parse_json_safe(job.get("metrics_json") or job.get("model_metrics_json"), {})
    if not isinstance(metrics, dict):
        metrics = {}
    params = _parse_json_safe(job.get("parameters_json"), {})
    class_names = params.get("class_names") if isinstance(params, dict) else None

    return {
        "job_id": job_id,
        "status": job["status"],
        "metrics": metrics,
        "class_names": class_names,
        "duration_seconds": job.get("duration_seconds"),
        "error_message": job.get("error_message"),
    }


def get_training_curves(conn: sqlite3.Connection, settings: Settings, job_id: int) -> dict:
    """Return epoch-by-epoch loss and accuracy curves for a training job."""
    from backend.services import evaluation_service

    job = job_repo.get(conn, job_id)
    if not job:
        raise NotFoundError(f"Training job {job_id} was not found.")

    run_dir: Path | None = None
    if job.get("run_dir"):
        p = Path(job["run_dir"])
        run_dir = p if p.is_absolute() else (settings.project_root / p).resolve()
    elif job.get("best_model_path"):
        run_dir = evaluation_service.resolve_run_dir(job["best_model_path"], settings)

    points = evaluation_service.load_training_curves(run_dir)
    if not points:
        # Fallback: parse epoch lines from progress_json if results.csv isn't written yet
        msgs = _parse_json_safe(job.get("progress_json"), [])
        if isinstance(msgs, list):
            for msg in msgs:
                m = re.search(
                    r"Epoch\s+(\d+)\s*/\s*(\d+).*?loss=([0-9.]+).*?(?:val_loss=([0-9.]+).*?)?acc_top1=([0-9.]+)%",
                    str(msg),
                    re.IGNORECASE,
                )
                if m:
                    points.append({
                        "epoch": int(m.group(1)),
                        "train_loss": float(m.group(3)),
                        "val_loss": float(m.group(4)) if m.group(4) else None,
                        "accuracy_top1": float(m.group(5)) / 100.0,
                    })
    return {
        "job_id": job_id,
        "status": job["status"],
        "architecture": job.get("architecture"),
        "points": points,
    }
