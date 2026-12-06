"""Pydantic models for trained model endpoints."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class ModelRegister(_Strict):
    product_id: int = Field(..., gt=0)
    name: str = Field(..., min_length=1, max_length=150, examples=["tyre-yolov8n-cls"])
    file_path: str = Field(
        ...,
        min_length=1,
        max_length=500,
        examples=["trained_models/tyre/run_20261128_093837/train/weights/best.pt"],
    )
    version: str | None = Field(None, min_length=1, max_length=50, examples=["1"])
    metrics: dict[str, Any] | None = None
    training_job_id: int | None = Field(None, gt=0)


class ModelOut(BaseModel):
    id: int
    product_id: int
    training_job_id: int | None = None
    name: str
    version: str
    file_path: str
    metrics_json: str | None = None
    metrics: dict[str, Any] | None = None
    architecture: str | None = None
    val_accuracy: float | None = None
    test_accuracy: float | None = None
    macro_f1: float | None = None
    has_test_evaluation: bool = False
    has_training_curves: bool = False
    is_active: bool
    file_exists: bool
    created_at: str
