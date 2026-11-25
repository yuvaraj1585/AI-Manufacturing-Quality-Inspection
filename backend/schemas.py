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
    name: str = Field(..., min_length=1, max_length=100, examples=["Automotive Oil Filter"])
    description: str = Field("", max_length=1000)


class ProductUpdate(_Strict):
    name: str | None = Field(None, min_length=1, max_length=100)
    description: str | None = Field(None, max_length=1000)

    @model_validator(mode="after")
    def _not_empty(self):
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to update (name or description).")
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
    dataset_count: int
    image_count: int
    created_at: str
    updated_at: str


class CategoryCreate(_Strict):
    name: str = Field(..., min_length=1, max_length=100)
    description: str = Field("", max_length=500)
    is_ok: bool = False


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
    image_count: int
    created_at: str
    updated_at: str


class DatasetDeleteOut(BaseModel):
    deleted_images: int
    files_not_removed: list[str]


# ---- images ------------------------------------------------------------------------
class ImageOut(BaseModel):
    id: int
    dataset_id: int
    product_id: int
    original_filename: str
    stored_filename: str
    file_size: int
    width: int
    height: int
    format: ImageFormat
    sha256: str
    sample_id: str | None
    label_status: LabelStatus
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
    total_size_bytes: int
    products: int | None = None
    datasets: int | None = None
    images_per_product: list[ProductCount]
    images_per_dataset: list[DatasetCount]
    format_distribution: dict[str, int]
    label_status_distribution: dict[str, int]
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
