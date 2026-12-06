"""Pydantic models: request validation and response shapes."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LabelStatus = Literal["unlabelled", "labelled", "needs_review"]
ImageFormat = Literal["JPEG", "PNG", "WEBP"]


class _Strict(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


# ---- products ----------------------------------------------------------------------
class ProductCreate(_Strict):
    name: str = Field(..., min_length=1, max_length=100, examples=["Car Tyre Rim"])
    description: str = Field("", max_length=1000)
    sku: str | None = Field(None, max_length=64)
    image_url: str | None = Field(None, max_length=500)


class ProductUpdate(_Strict):
    name: str | None = Field(None, min_length=1, max_length=100)
    description: str | None = Field(None, max_length=1000)
    sku: str | None = Field(None, max_length=64)
    image_url: str | None = Field(None, max_length=500)

    @model_validator(mode="after")
    def _not_empty(self):
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to update (name, description, sku, or image_url).")
        if "name" in self.model_fields_set and self.name is None:
            raise ValueError("name cannot be null.")
        if "description" in self.model_fields_set and self.description is None:
            raise ValueError("description cannot be null.")
        return self


class ProductOut(BaseModel):
    id: int
    name: str
    slug: str
    description: str
    sku: str | None = None
    image_url: str | None = None
    dataset_count: int
    image_count: int
    uploaded_image_count: int = 0
    filesystem_image_count: int = 0
    category_count: int = 0
    model_count: int = 0
    active_model_name: str | None = None
    active_model_version: str | None = None
    created_at: str
    updated_at: str


class CategoryCreate(_Strict):
    name: str = Field(..., min_length=1, max_length=100)
    description: str = Field("", max_length=500)
    is_ok: bool = False


class CategoryUpdate(_Strict):
    name: str | None = Field(None, min_length=1, max_length=100)
    description: str | None = Field(None, max_length=500)
    sort_order: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _not_empty(self):
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to update (name, description, or sort_order).")
        if any(getattr(self, f) is None for f in self.model_fields_set):
            raise ValueError("Fields cannot be null.")
        return self


class CategoryOut(BaseModel):
    id: int
    product_id: int
    name: str
    description: str
    is_ok: bool
    sort_order: int


# ---- datasets ----------------------------------------------------------------------
class DatasetCreate(_Strict):
    product_id: int = Field(..., gt=0)
    name: str = Field(..., min_length=1, max_length=100, examples=["Batch 1 - morning shift"])
    description: str = Field("", max_length=1000)


class FilesystemDatasetRegister(_Strict):
    product_id: int = Field(..., gt=0)
    source_path: str = Field(..., min_length=1, max_length=500, examples=["dataset/tyre"])
    name: str | None = Field(None, min_length=1, max_length=100)
    description: str = Field("", max_length=1000)


class DatasetUpdate(_Strict):
    name: str | None = Field(None, min_length=1, max_length=100)
    description: str | None = Field(None, max_length=1000)

    @model_validator(mode="after")
    def _not_empty(self):
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to update (name or description).")
        if any(getattr(self, f) is None for f in self.model_fields_set):
            raise ValueError("Fields cannot be null.")
        return self


class DatasetOut(BaseModel):
    id: int
    product_id: int
    product_name: str
    name: str
    description: str
    source_type: Literal["uploaded", "filesystem"] = "uploaded"
    source_path: str | None = None
    is_read_only: bool = False
    image_count: int
    total_size_bytes: int = 0
    splits: dict[str, int] | None = None
    class_counts: dict[str, int] | None = None
    split_class_counts: dict[str, dict[str, int]] | None = None
    created_at: str
    updated_at: str


class DatasetDeleteOut(BaseModel):
    deleted_images: int
    files_not_removed: list[str]


# ---- images ------------------------------------------------------------------------
class ImageOut(BaseModel):
    id: int | None = None
    uid: str | None = None
    dataset_id: int
    dataset_name: str | None = None
    product_id: int
    product_name: str | None = None
    original_filename: str
    stored_filename: str
    file_size: int
    width: int
    height: int
    format: ImageFormat
    sha256: str = ""
    sample_id: str | None = None
    label_status: LabelStatus
    label_result: Literal["OK", "NG"] | None = None
    class_label: str | None = None
    split: str | None = None
    source_type: Literal["uploaded", "filesystem"] = "uploaded"
    read_only: bool = False
    fs_token: str | None = None
    uploaded_at: str
    updated_at: str
    file_url: str
    thumbnail_url: str
    duplicate_of: int | None = Field(None, description="Id of an identical image already in this dataset, if any.")


class ImageListOut(BaseModel):
    items: list[ImageOut]
    total: int
    limit: int
    offset: int


class ImageUpdate(_Strict):
    label_status: LabelStatus | None = None
    sample_id: str | None = Field(None, max_length=100, description="Physical sample id; images sharing it stay in one split.")

    @model_validator(mode="after")
    def _not_empty(self):
        if not self.model_fields_set:
            raise ValueError("Provide label_status and/or sample_id.")
        if "label_status" in self.model_fields_set and self.label_status is None:
            raise ValueError("label_status cannot be null.")
        return self


class RejectedFile(BaseModel):
    filename: str
    code: str
    message: str


class BatchUploadOut(BaseModel):
    accepted: list[ImageOut]
    rejected: list[RejectedFile]
    accepted_count: int
    rejected_count: int


class ImageDeleteOut(BaseModel):
    deleted: bool
    image_id: int
    file_was_missing: bool


class ConsistencyOut(BaseModel):
    dataset_id: int
    records_checked: int
    missing_files: list[dict]
    orphan_files: list[str]
    consistent: bool


# ---- statistics --------------------------------------------------------------------
class ProductCount(BaseModel):
    product_id: int
    product_name: str
    image_count: int


class DatasetCount(BaseModel):
    dataset_id: int
    dataset_name: str
    product_id: int
    product_name: str
    image_count: int


class Resolution(BaseModel):
    width: int
    height: int
    count: int


class Dimensions(BaseModel):
    min_width: int | None
    max_width: int | None
    avg_width: float | None
    min_height: int | None
    max_height: int | None
    avg_height: float | None
    common_resolutions: list[Resolution]


class StatsOut(BaseModel):
    total_images: int
    uploaded_images: int = 0
    filesystem_images: int = 0
    total_size_bytes: int
    products: int | None = None
    datasets: int | None = None
    uploaded_datasets: int | None = None
    filesystem_datasets: int | None = None
    defect_categories: int | None = None
    trained_models: int | None = None
    active_models: int | None = None
    inspection_records: int | None = None
    inspection_summary: dict[str, int] | None = None
    recent_inspections: list[dict] = Field(default_factory=list)
    inspection_trends: list[dict] = Field(default_factory=list)
    images_per_product: list[ProductCount]
    images_per_dataset: list[DatasetCount]
    format_distribution: dict[str, int]
    label_status_distribution: dict[str, int]
    split_distribution: dict[str, int] = Field(default_factory=dict)
    class_distribution: dict[str, int] = Field(default_factory=dict)
    model_evaluations: list[dict] = Field(default_factory=list)
    dimensions: Dimensions
    scope: dict


class SplitBucket(BaseModel):
    images: int
    groups: int
    image_ids: list[int]


class SplitPreviewOut(BaseModel):
    dataset_id: int
    seed: int
    ratios: dict[str, float]
    total_images: int
    total_groups: int
    splits: dict[str, SplitBucket]
    groups_spanning_multiple_splits: int
    warnings: list[str]


# ---- manual image annotation -------------------------------------------------------
class BoundingBoxCreate(_Strict):
    category_id: int = Field(..., gt=0)
    x: float = Field(..., ge=0, le=1)
    y: float = Field(..., ge=0, le=1)
    width: float = Field(..., gt=0, le=1)
    height: float = Field(..., gt=0, le=1)

    @model_validator(mode="after")
    def _inside_image(self):
        if self.x + self.width > 1.000001 or self.y + self.height > 1.000001:
            raise ValueError("Bounding box must stay inside the image.")
        return self


class ImageAnnotationSave(_Strict):
    result: Literal["OK", "NG"]
    annotations: list[BoundingBoxCreate] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def _consistent_result(self):
        if self.result == "OK" and self.annotations:
            raise ValueError("An OK image cannot contain defect bounding boxes.")
        if self.result == "NG" and not self.annotations:
            raise ValueError("An NG image must have at least one defect bounding box.")
        return self


class BoundingBoxOut(BaseModel):
    id: int
    category_id: int
    category_name: str
    x: float
    y: float
    width: float
    height: float


class ImageAnnotationOut(BaseModel):
    image_id: int
    result: Literal["OK", "NG"] | None
    annotations: list[BoundingBoxOut]
    updated_at: str | None


# ---- dataset validation (Stage 5) --------------------------------------------------
class ValidationIssueOut(BaseModel):
    code: str
    message: str
    image_id: int | None = None


class ValidationSummaryOut(BaseModel):
    total_images: int
    ok_images: int
    ng_images: int
    unlabelled_images: int
    needs_review_images: int
    total_annotations: int


class ValidationCategoryOut(BaseModel):
    class_id: int
    category_id: int
    name: str
    annotation_count: int


class ValidationSplitsOut(BaseModel):
    train: int
    val: int
    test: int


class DatasetValidationOut(BaseModel):
    dataset_id: int
    source_type: Literal["uploaded", "filesystem"] = "uploaded"
    source_path: str | None = None
    status: Literal["READY", "NOT_READY"]
    ready_for_export: bool
    validated_at: str
    summary: ValidationSummaryOut
    categories: list[ValidationCategoryOut]
    splits: ValidationSplitsOut
    split_class_counts: dict[str, dict[str, int]] | None = None
    class_counts: dict[str, int] | None = None
    format_distribution: dict[str, int] | None = None
    dimensions: Dimensions | None = None
    errors: list[ValidationIssueOut]
    warnings: list[ValidationIssueOut]
    recommendations: list[str] = Field(default_factory=list)


class YoloExportOut(BaseModel):
    export_id: str
    dataset_id: int
    total_images: int
    splits: ValidationSplitsOut
    num_classes: int
    zip_filename: str
    zip_size_bytes: int
    download_url: str
    created_at: str


# Re-export training schemas for convenience
from backend.schemas_training import (  # noqa: E402
    DatasetValidationOut as TrainingDatasetValidationOut,
    TrainingJobCreate,
    TrainingJobListOut,
    TrainingJobOut,
    TrainingMetricsOut,
)
