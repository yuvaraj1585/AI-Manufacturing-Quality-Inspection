"""Training API endpoints.

POST   /training/jobs              — start a new training job
GET    /training/jobs              — list training jobs
GET    /training/jobs/{job_id}     — get job details + live progress
GET    /training/jobs/{job_id}/metrics — get training metrics
POST   /training/validate-dataset  — validate a dataset before training
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, Query

from backend.config import Settings
from backend.dependencies import get_db, get_settings
from backend.schemas_training import (
    DatasetValidationOut,
    TrainingJobCreate,
    TrainingJobListOut,
    TrainingJobOut,
    TrainingMetricsOut,
)
from backend.services import classification_dataset_service, training_service
from backend.training.train_classifier import validate_dataset

router = APIRouter(prefix="/training", tags=["Training"])


@router.post(
    "/jobs",
    response_model=TrainingJobOut,
    status_code=202,
    summary="Start a new training job",
)
def create_training_job(
    body: TrainingJobCreate,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return training_service.create_training_job(
        conn,
        settings,
        body.product_id,
        dataset_id=body.dataset_id,
        dataset_dir=body.dataset_dir,
        label_mode=body.label_mode,
        model_name=body.model_name,
        image_size=body.image_size,
        epochs=body.epochs,
        batch_size=body.batch_size,
        patience=body.patience,
        device=body.device,
        lr0=body.lr0,
        seed=body.seed,
    )


@router.get(
    "/jobs",
    response_model=list[TrainingJobListOut],
    summary="List training jobs",
)
def list_training_jobs(
    product_id: int | None = Query(None, gt=0),
    conn=Depends(get_db),
):
    return training_service.list_training_jobs(conn, product_id)


@router.get(
    "/jobs/{job_id}",
    response_model=TrainingJobOut,
    summary="Get training job details and progress",
)
def get_training_job(job_id: int, conn=Depends(get_db)):
    return training_service.get_training_job(conn, job_id)


@router.get(
    "/jobs/{job_id}/metrics",
    response_model=TrainingMetricsOut,
    summary="Get training metrics for a completed job",
)
def get_training_metrics(job_id: int, conn=Depends(get_db)):
    return training_service.get_training_metrics(conn, job_id)


@router.get(
    "/jobs/{job_id}/curves",
    summary="Get epoch-by-epoch training loss and validation accuracy curves",
)
def get_training_curves(
    job_id: int,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return training_service.get_training_curves(conn, settings, job_id)


@router.post(
    "/validate-dataset",
    response_model=DatasetValidationOut,
    summary="Validate a classification dataset before training",
)
def validate_training_dataset(
    product_id: int = Query(..., gt=0),
    dataset_id: int | None = Query(None, gt=0),
    dataset_dir: str | None = Query(None),
    label_mode: Literal["auto", "binary", "category"] = Query("auto"),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    from backend.database import products as product_repo
    from backend.errors import NotFoundError, ValidationFailed

    product = product_repo.get(conn, product_id)
    if not product:
        raise NotFoundError(f"Product {product_id} was not found.")

    if dataset_id is not None and dataset_dir:
        raise ValidationFailed("Provide either dataset_id or dataset_dir, not both.")

    if dataset_id is not None:
        from backend.database import datasets as dataset_repo
        from backend.services import filesystem_dataset_service as fs_service

        ds = dataset_repo.get(conn, dataset_id)
        if not ds:
            raise NotFoundError(f"Dataset {dataset_id} was not found.")
        if ds.get("source_type") == "filesystem" and ds.get("source_path"):
            ds_path = fs_service.resolve_dataset_path(ds["source_path"], settings)
            check = validate_dataset(ds_path)
            return {
                "valid": check.valid,
                "errors": check.errors,
                "warnings": check.warnings,
                "class_names": check.class_names,
                "split_counts": check.split_counts,
            }
        return classification_dataset_service.validate_db_dataset_for_classification(
            conn,
            settings,
            product_id,
            dataset_id,
            label_mode=label_mode,
        )

    if dataset_dir:
        ds_path = Path(dataset_dir)
    else:
        ds_path = settings.project_root / "dataset" / product["slug"]

    check = validate_dataset(ds_path)
    return {
        "valid": check.valid,
        "errors": check.errors,
        "warnings": check.warnings,
        "class_names": check.class_names,
        "split_counts": check.split_counts,
    }
