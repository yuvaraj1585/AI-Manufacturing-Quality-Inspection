from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.dependencies import get_db
from backend.schemas import ImageAnnotationOut, ImageAnnotationSave
from backend.services import annotation_service

router = APIRouter(tags=["Image annotations"])


@router.get("/images/{image_id}/annotations", response_model=ImageAnnotationOut, summary="Get image annotations")
def get_image_annotations(image_id: int, conn=Depends(get_db)):
    return annotation_service.get_annotations(conn, image_id)


@router.put("/images/{image_id}/annotations", response_model=ImageAnnotationOut, summary="Save image classification and defect boxes")
def save_image_annotations(image_id: int, body: ImageAnnotationSave, conn=Depends(get_db)):
    return annotation_service.save_annotations(
        conn, image_id, body.result, [box.model_dump() for box in body.annotations]
    )
