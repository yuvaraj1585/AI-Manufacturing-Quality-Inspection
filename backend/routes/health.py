from __future__ import annotations

import platform
import sqlite3

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from backend.config import ALLOWED_EXTENSIONS, PROJECT_OBJECTIVE, Settings
from backend.dependencies import get_db, get_settings
from backend.utils import utc_now_iso

router = APIRouter(tags=["System"])


@router.get("/health", summary="Health check")
def health(conn=Depends(get_db)):
    try:
        conn.execute("SELECT 1").fetchone()
        database = "ok"
    except sqlite3.Error:
        database = "error"
    body = {"status": "ok" if database == "ok" else "degraded", "database": database, "time": utc_now_iso()}
    return JSONResponse(body, status_code=200 if database == "ok" else 503)


@router.get("/info", summary="API information")
def info(settings: Settings = Depends(get_settings)):
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "objective": PROJECT_OBJECTIVE,
        "python": platform.python_version(),
        "upload": {
            "allowed_extensions": list(ALLOWED_EXTENSIONS),
            "max_file_mb": settings.max_upload_mb,
            "max_files_per_batch": settings.max_batch_files,
        },
        "docs": "/docs",
        "features": {
            "product_management": "available",
            "image_upload": "available",
            "dataset_management": "available",
            "dataset_statistics": "available",
            "split_planning": "available",
            "annotation": "available",
            "yolo_export": "available",
            "training": "available",
            "model_management": "available",
            "image_inspection": "available",
            "live_camera_inspection": "not_implemented",
            "defect_detection": "not_implemented",
        },
    }
