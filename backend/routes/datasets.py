from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse

from backend.config import Settings
from backend.dependencies import get_db, get_settings
from backend.schemas import (
    ConsistencyOut, DatasetCreate, DatasetDeleteOut, DatasetOut, DatasetUpdate,
    DatasetValidationOut, FilesystemDatasetRegister, SplitPreviewOut, StatsOut, YoloExportOut,
)
from backend.services import (
    dataset_service, dataset_validation_service, filesystem_dataset_service,
    image_service, split_service, stats_service, yolo_export_service,
)

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("", response_model=DatasetOut, status_code=201, summary="Create a dataset for a product")
def create_dataset(body: DatasetCreate, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    return dataset_service.create_dataset(conn, settings, body.product_id, body.name, body.description)


@router.post("/filesystem", response_model=DatasetOut, status_code=201, summary="Register an existing filesystem dataset")
def register_filesystem_dataset(
    body: FilesystemDatasetRegister,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    row = filesystem_dataset_service.register_filesystem_dataset(
        conn, settings, body.product_id, body.source_path, name=body.name, description=body.description
    )
    return dataset_service.get_dataset(conn, row["id"], settings)


@router.post("/sync-filesystem", response_model=list[DatasetOut], summary="Discover and register filesystem datasets for existing products")
def sync_filesystem_datasets(conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    filesystem_dataset_service.sync_filesystem_datasets(conn, settings)
    return dataset_service.list_datasets(conn, settings=settings)


@router.get("", response_model=list[DatasetOut], summary="List datasets (optionally for one product)")
def list_datasets(
    product_id: int | None = Query(None, gt=0),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return dataset_service.list_datasets(conn, product_id, settings=settings)


@router.get("/{dataset_id}", response_model=DatasetOut, summary="Get dataset details")
def get_dataset(dataset_id: int, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    return dataset_service.get_dataset(conn, dataset_id, settings=settings)


@router.patch("/{dataset_id}", response_model=DatasetOut, summary="Update a dataset")
def update_dataset(
    dataset_id: int,
    body: DatasetUpdate,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return dataset_service.update_dataset(conn, dataset_id, body.model_dump(exclude_unset=True), settings=settings)


@router.delete("/{dataset_id}", response_model=DatasetDeleteOut, summary="Delete a dataset")
def delete_dataset(
    dataset_id: int,
    force: bool = Query(False, description="Required to delete a dataset that still contains images."),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return dataset_service.delete_dataset(conn, settings, dataset_id, force)


@router.get("/{dataset_id}/stats", response_model=StatsOut, summary="Statistics for one dataset")
def dataset_stats(dataset_id: int, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    return stats_service.get_stats(conn, dataset_id=dataset_id, settings=settings)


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
    settings: Settings = Depends(get_settings),
):
    return split_service.preview_split(conn, dataset_id, train, val, test, seed, settings=settings)


@router.get("/{dataset_id}/fs-images/file", summary="Preview an image from a registered filesystem dataset")
def filesystem_image_file(
    dataset_id: int,
    token: str = Query(..., min_length=1),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    from backend.errors import NotFoundError
    dataset = dataset_service.get_dataset(conn, dataset_id, settings)
    if dataset.get("source_type") != "filesystem" or not dataset.get("source_path"):
        raise NotFoundError(f"Dataset {dataset_id} is not a filesystem dataset.")
    ds_root = filesystem_dataset_service.resolve_dataset_path(dataset["source_path"], settings)
    path = filesystem_dataset_service.resolve_fs_image_path(ds_root, token)
    media_types = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp"}
    return FileResponse(path, media_type=media_types.get(path.suffix.lower(), "image/jpeg"), filename=path.name, content_disposition_type="inline")


@router.get("/{dataset_id}/fs-images/thumbnail", summary="Get a cached thumbnail for a filesystem dataset image")
def filesystem_image_thumbnail(
    dataset_id: int,
    token: str = Query(..., min_length=1),
    size: int = Query(256, ge=32, le=1024),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    from backend.errors import NotFoundError
    dataset = dataset_service.get_dataset(conn, dataset_id, settings)
    if dataset.get("source_type") != "filesystem" or not dataset.get("source_path"):
        raise NotFoundError(f"Dataset {dataset_id} is not a filesystem dataset.")
    ds_root = filesystem_dataset_service.resolve_dataset_path(dataset["source_path"], settings)
    thumb = filesystem_dataset_service.fs_thumbnail_path(settings, dataset["product_id"], dataset_id, ds_root, token, size)
    return FileResponse(thumb, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


def _validation_cache(request: Request) -> dict[int, dict]:
    cache = getattr(request.app.state, "validation_reports", None)
    if cache is None:
        cache = {}
        request.app.state.validation_reports = cache
    return cache


@router.post(
    "/{dataset_id}/validate",
    response_model=DatasetValidationOut,
    summary="Validate dataset readiness for YOLO export",
)
def validate_dataset(
    dataset_id: int,
    request: Request,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    report = dataset_validation_service.validate_dataset(conn, settings, dataset_id)
    _validation_cache(request)[dataset_id] = report
    return report


@router.get(
    "/{dataset_id}/validation",
    response_model=DatasetValidationOut,
    summary="Retrieve the latest dataset validation report",
)
def get_dataset_validation(
    dataset_id: int,
    request: Request,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    dataset_service.get_dataset(conn, dataset_id)
    cache = _validation_cache(request)
    if dataset_id in cache:
        return cache[dataset_id]
    report = dataset_validation_service.validate_dataset(conn, settings, dataset_id)
    cache[dataset_id] = report
    return report


@router.post(
    "/{dataset_id}/export",
    response_model=YoloExportOut,
    summary="Export validated dataset in YOLO format as a downloadable ZIP",
)
def export_yolo_dataset(
    dataset_id: int,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return yolo_export_service.export_yolo_dataset(conn, settings, dataset_id)


@router.get(
    "/{dataset_id}/exports/{export_id}/download",
    summary="Download a generated YOLO dataset ZIP archive",
)
def download_yolo_export(
    dataset_id: int,
    export_id: str,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    zip_path, filename = yolo_export_service.get_export_zip_path(conn, settings, dataset_id, export_id)
    return FileResponse(zip_path, media_type="application/zip", filename=filename)
