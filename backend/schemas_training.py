"""Pydantic models for training endpoints."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


# ---- Training job request ------------------------------------------------

class TrainingJobCreate(_Strict):
    product_id: int = Field(..., gt=0)
    dataset_id: int | None = Field(
        None,
        gt=0,
        description="Database dataset ID to validate, split safely, and train on.",
    )
    dataset_dir: str | None = Field(
        None,
        max_length=500,
        description="Filesystem path to a prepared classification dataset root. "
                    "If omitted (and dataset_id is omitted), defaults to dataset/<product_slug>/.",
    )
    label_mode: Literal["auto", "binary", "category"] = Field(
        "auto",
        description="How database annotations map to classification classes ('auto', 'binary', or 'category').",
    )
    model_name: str = Field("yolov8n-cls", description="YOLO model architecture.")
    image_size: int = Field(224, ge=32, le=1280, description="Training image size in pixels.")
    epochs: int = Field(50, ge=1, le=1000, description="Maximum training epochs.")
    batch_size: int = Field(16, ge=1, le=256, description="Batch size.")
    patience: int = Field(10, ge=0, le=200, description="Early-stopping patience (0 = disabled).")
    device: str = Field("", max_length=32, description="Device: '', 'cpu', '0', 'cuda:0'.")
    lr0: float = Field(0.01, gt=0, le=1, description="Initial learning rate.")
    seed: int = Field(42, ge=0, description="Random seed for reproducibility.")


# ---- Training job response ------------------------------------------------

class TrainingJobOut(BaseModel):
    id: int
    product_id: int
    dataset_id: int
    dataset_name: str | None = None
    status: str
    architecture: str | None = None
    label_mode: str | None = None
    device: str | None = None
    current_stage: str | None = None
    current_epoch: int | None = None
    total_epochs: int | None = None
    progress_pct: float | None = None
    train_loss: float | None = None
    val_loss: float | None = None
    val_accuracy: float | None = None
    parameters_json: str | None = None
    error_message: str | None = None
    run_dir: str | None = None
    best_model_path: str | None = None
    duration_seconds: float | None = None
    model_id: int | None = None
    metrics: dict[str, Any] | None = None
    started_at: str | None = None
    finished_at: str | None = None
    created_at: str
    updated_at: str
    live_status: str | None = None
    progress_messages: list[str] = Field(default_factory=list)
    result_summary: dict[str, Any] | None = None


class TrainingJobListOut(BaseModel):
    id: int
    product_id: int
    dataset_id: int
    dataset_name: str | None = None
    status: str
    architecture: str | None = None
    label_mode: str | None = None
    device: str | None = None
    current_stage: str | None = None
    current_epoch: int | None = None
    total_epochs: int | None = None
    progress_pct: float | None = None
    train_loss: float | None = None
    val_loss: float | None = None
    val_accuracy: float | None = None
    error_message: str | None = None
    duration_seconds: float | None = None
    model_id: int | None = None
    metrics: dict[str, Any] | None = None
    started_at: str | None = None
    finished_at: str | None = None
    created_at: str
    updated_at: str
    live_status: str | None = None
    progress_messages: list[str] = Field(default_factory=list)


class TrainingMetricsOut(BaseModel):
    job_id: int
    status: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    class_names: list[str] | None = None
    duration_seconds: float | None = None
    error_message: str | None = None
    message: str | None = None


class DatasetValidationOut(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    class_names: list[str] = Field(default_factory=list)
    split_counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    resolved_label_mode: str | None = None
    total_images: int | None = None
    labelled_images: int | None = None
    unlabelled_images: int | None = None
    needs_review_images: int | None = None
