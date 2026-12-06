"""Pydantic models for quality inspection endpoints."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

InspectionOutcome = Literal["OK", "NG"]


class InspectionOut(BaseModel):
    id: int
    product_id: int
    product_name: str
    product_slug: str
    trained_model_id: int | None = None
    model_name: str | None = None
    model_version: str | None = None
    image_path: str
    image_url: str
    result: InspectionOutcome
    defect_category_id: int | None = None
    defect_category_name: str | None = None
    confidence: float | None = None
    bbox_json: str | None = None
    inspected_at: str
    created_at: str
    predicted_class: str | None = None
    probabilities: dict[str, float] | None = None


class InspectionSummaryOut(BaseModel):
    total: int
    ok_count: int
    ng_count: int


class InspectionListOut(BaseModel):
    items: list[InspectionOut]
    total: int
    limit: int
    offset: int
    summary: InspectionSummaryOut
