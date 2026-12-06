"""Quality inspection API endpoints.

POST /inspections                   — upload an image and run active-model inspection
GET  /inspections                   — list past inspection records (filterable)
GET  /inspections/{inspection_id}   — get a single inspection record
GET  /inspections/{inspection_id}/image — serve the inspected image
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse

from backend.config import Settings
from backend.dependencies import get_db, get_settings
from backend.schemas_inspections import InspectionListOut, InspectionOut
from backend.services import prediction_service

router = APIRouter(prefix="/inspections", tags=["Inspections"])

_SUFFIX_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


@router.post(
    "",
    response_model=InspectionOut,
    status_code=201,
    summary="Inspect a product image using the active trained model",
)
def run_inspection(
    product_id: int = Form(..., gt=0),
    file: UploadFile = File(..., description="JPG, JPEG, PNG or WEBP"),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return prediction_service.inspect_uploaded_image(
        conn, settings, product_id, file.filename, file.file
    )


@router.get(
    "",
    response_model=InspectionListOut,
    summary="List quality inspection records",
)
def list_inspections(
    product_id: int | None = Query(None, gt=0),
    result: Literal["OK", "NG"] | None = Query(None),
    model_id: int | None = Query(None, gt=0),
    search: str | None = Query(None, max_length=100),
    sort: Literal["newest", "oldest", "confidence_desc", "confidence_asc"] = Query("newest"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    conn=Depends(get_db),
):
    return prediction_service.list_inspections(
        conn,
        product_id=product_id,
        result=result,
        model_id=model_id,
        search=search,
        sort=sort,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{inspection_id}",
    response_model=InspectionOut,
    summary="Get details for one inspection record",
)
def get_inspection(inspection_id: int, conn=Depends(get_db)):
    return prediction_service.get_inspection(conn, inspection_id)


@router.get(
    "/{inspection_id}/image",
    summary="Preview the inspected image",
)
def get_inspection_image(
    inspection_id: int,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    path = prediction_service.resolve_inspection_image_path(conn, settings, inspection_id)
    media_type = _SUFFIX_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type, content_disposition_type="inline")
