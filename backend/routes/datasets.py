from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from backend.config import Settings
from backend.dependencies import get_db, get_settings
from backend.schemas import (
    ConsistencyOut, DatasetCreate, DatasetDeleteOut, DatasetOut, DatasetUpdate, SplitPreviewOut, StatsOut,
)
from backend.services import dataset_service, image_service, split_service, stats_service

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("", response_model=DatasetOut, status_code=201, summary="Create a dataset for a product")
def create_dataset(body: DatasetCreate, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    return dataset_service.create_dataset(conn, settings, body.product_id, body.name, body.description)


@router.get("", response_model=list[DatasetOut], summary="List datasets (optionally for one product)")
def list_datasets(product_id: int | None = Query(None, gt=0), conn=Depends(get_db)):
    return dataset_service.list_datasets(conn, product_id)


@router.get("/{dataset_id}", response_model=DatasetOut, summary="Get dataset details")
def get_dataset(dataset_id: int, conn=Depends(get_db)):
    return dataset_service.get_dataset(conn, dataset_id)


@router.patch("/{dataset_id}", response_model=DatasetOut, summary="Update a dataset")
def update_dataset(dataset_id: int, body: DatasetUpdate, conn=Depends(get_db)):
    return dataset_service.update_dataset(conn, dataset_id, body.model_dump(exclude_unset=True))


@router.delete("/{dataset_id}", response_model=DatasetDeleteOut, summary="Delete a dataset")
def delete_dataset(
    dataset_id: int,
    force: bool = Query(False, description="Required to delete a dataset that still contains images."),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return dataset_service.delete_dataset(conn, settings, dataset_id, force)


@router.get("/{dataset_id}/stats", response_model=StatsOut, summary="Statistics for one dataset")
def dataset_stats(dataset_id: int, conn=Depends(get_db)):
    return stats_service.get_stats(conn, dataset_id=dataset_id)


@router.get("/{dataset_id}/consistency", response_model=ConsistencyOut, summary="Check database records against files on disk")
def dataset_consistency(dataset_id: int, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    return image_service.consistency_check(conn, settings, dataset_id)


@router.get("/{dataset_id}/split-preview", response_model=SplitPreviewOut, summary="Preview a leakage-safe train/val/test split")
def split_preview(
    dataset_id: int,
    train: float = Query(0.7, ge=0, le=1),
    val: float = Query(0.2, ge=0, le=1),
    test: float = Query(0.1, ge=0, le=1),
    seed: int = Query(42),
    conn=Depends(get_db),
):
    return split_service.preview_split(conn, dataset_id, train, val, test, seed)
