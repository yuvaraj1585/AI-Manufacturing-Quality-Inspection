"""Trained model management API endpoints.

POST /models                    — register an existing trained model file
GET  /models?product_id=...     — list models for a product
GET  /models/active?product_id= — get the active model for a product
GET  /models/{model_id}         — get details for a single model
POST /models/{model_id}/activate — activate a model for its product
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from backend.config import Settings
from backend.dependencies import get_db, get_settings
from backend.schemas_models import ModelOut, ModelRegister
from backend.services import evaluation_service, model_service

router = APIRouter(prefix="/models", tags=["Models"])


@router.post(
    "",
    response_model=ModelOut,
    status_code=201,
    summary="Register an existing trained model",
)
def register_model(
    body: ModelRegister,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return model_service.register_model(
        conn,
        body.product_id,
        body.name,
        body.file_path,
        version=body.version,
        metrics=body.metrics,
        training_job_id=body.training_job_id,
        settings=settings,
    )


@router.get(
    "",
    response_model=list[ModelOut],
    summary="List registered models for a product",
)
def list_models(
    product_id: int = Query(..., gt=0),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return model_service.list_models(conn, product_id, settings=settings)


@router.get(
    "/active",
    response_model=ModelOut,
    summary="Get the active model for a product",
)
def get_active_model(
    product_id: int = Query(..., gt=0),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return model_service.get_active_model(conn, product_id, settings=settings)


@router.get(
    "/{model_id}",
    response_model=ModelOut,
    summary="Get model details",
)
def get_model(
    model_id: int,
    product_id: int | None = Query(None, gt=0),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return model_service.get_model(conn, model_id, product_id=product_id, settings=settings)


@router.post(
    "/{model_id}/activate",
    response_model=ModelOut,
    summary="Activate a trained model for its product",
)
def activate_model(
    model_id: int,
    product_id: int | None = Query(None, gt=0, description="Optional product id to verify ownership"),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    target_product_id = product_id
    if target_product_id is None:
        target_product_id = model_service.get_model(conn, model_id, settings=settings)["product_id"]
    return model_service.activate_model(conn, target_product_id, model_id, settings=settings)


@router.post(
    "/{model_id}/deactivate",
    response_model=ModelOut,
    summary="Deactivate a trained model",
)
def deactivate_model(
    model_id: int,
    product_id: int | None = Query(None, gt=0, description="Optional product id to verify ownership"),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    target_product_id = product_id
    if target_product_id is None:
        target_product_id = model_service.get_model(conn, model_id, settings=settings)["product_id"]
    return model_service.deactivate_model(conn, target_product_id, model_id, settings=settings)


@router.get(
    "/{model_id}/evaluation",
    summary="Get validation metrics, training curves, and independent test evaluation report for a model",
)
def get_model_evaluation(
    model_id: int,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    model = model_service.get_model(conn, model_id, settings=settings)
    return evaluation_service.load_model_evaluation(model, settings)


@router.post(
    "/{model_id}/evaluate",
    summary="Run independent test-split evaluation for a registered model",
)
def run_model_evaluation(
    model_id: int,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return evaluation_service.evaluate_model_on_test_split(conn, settings, model_id)


@router.get(
    "/{model_id}/artifacts/{artifact_key}",
    summary="Serve a training or evaluation plot image for a registered model",
)
def get_model_artifact(
    model_id: int,
    artifact_key: str,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    path = evaluation_service.resolve_model_artifact(conn, model_id, artifact_key, settings)
    return FileResponse(path, media_type="image/png")
