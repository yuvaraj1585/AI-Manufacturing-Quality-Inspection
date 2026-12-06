from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from backend.config import Settings
from backend.dependencies import get_db, get_settings
from backend.error_handlers import error_body
from backend.schemas import (
    BatchUploadOut, ImageDeleteOut, ImageFormat, ImageListOut, ImageOut, ImageUpdate, LabelStatus,
)
from backend.services import image_service

router = APIRouter(tags=["Images"])

_MEDIA_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


@router.post(
    "/datasets/{dataset_id}/images",
    response_model=ImageOut,
    status_code=201,
    summary="Upload one image to a dataset",
)
def upload_image(
    dataset_id: int,
    file: UploadFile = File(..., description="JPG, JPEG, PNG or WEBP"),
    sample_id: str | None = Form(None, description="Physical sample id (keeps related photos in one split)"),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return image_service.upload_single(conn, settings, dataset_id, file.filename, file.file, sample_id)


@router.post(
    "/datasets/{dataset_id}/images/batch",
    response_model=BatchUploadOut,
    status_code=201,
    summary="Upload several images at once",
    description="Valid files are saved even if others are rejected; check `rejected` for per-file reasons. "
    "If every file is rejected the response is 422.",
)
def upload_images(
    dataset_id: int,
    files: list[UploadFile] = File(..., description="One or more JPG, JPEG, PNG or WEBP files"),
    sample_id: str | None = Form(None, description="Applied to every file in this upload"),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    result = image_service.upload_images(conn, settings, dataset_id, [(f.filename, f.file) for f in files], sample_id)
    if result["accepted_count"] == 0:
        return JSONResponse(
            status_code=422,
            content=error_body("all_files_rejected", "None of the files could be accepted.", result),
        )
    return result


@router.get("/images", response_model=ImageListOut, summary="Search and filter images")
def list_images(
    product_id: int | None = Query(None, gt=0),
    dataset_id: int | None = Query(None, gt=0),
    label_status: LabelStatus | None = None,
    format: ImageFormat | None = None,
    split: Literal["train", "val", "test"] | None = None,
    class_label: str | None = Query(None, max_length=100),
    source_type: Literal["uploaded", "filesystem"] | None = None,
    search: str | None = Query(None, max_length=100, description="Matches original filename or sample id"),
    sort: str = Query("newest", pattern="^(newest|oldest|name|size)$"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return image_service.search_images(
        conn,
        settings=settings,
        product_id=product_id,
        dataset_id=dataset_id,
        label_status=label_status,
        image_format=format,
        split=split,
        class_label=class_label.strip() if class_label else None,
        source_type=source_type,
        text=search.strip() if search else None,
        sort=sort,
        limit=limit,
        offset=offset,
    )


@router.get("/images/{image_id}", response_model=ImageOut, summary="Get image metadata")
def get_image(image_id: int, conn=Depends(get_db)):
    return image_service.get_public_image(conn, image_id)


@router.get("/images/{image_id}/file", summary="Download / preview the original image")
def image_file(image_id: int, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    path, image = image_service.raw_file_path(conn, settings, image_id)
    return FileResponse(path, media_type=_MEDIA_TYPES[image["format"]], filename=image["original_filename"], content_disposition_type="inline")


@router.get("/images/{image_id}/thumbnail", summary="Get a small JPEG preview")
def image_thumbnail(
    image_id: int,
    size: int = Query(256, ge=32, le=1024),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    path = image_service.thumbnail_path(conn, settings, image_id, size)
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@router.patch("/images/{image_id}", response_model=ImageOut, summary="Update label status or sample id")
def update_image(image_id: int, body: ImageUpdate, conn=Depends(get_db)):
    return image_service.update_image(conn, image_id, body.model_dump(exclude_unset=True))


@router.delete("/images/{image_id}", response_model=ImageDeleteOut, summary="Delete an image (record and file)")
def delete_image(image_id: int, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    return image_service.delete_image(conn, settings, image_id)
