from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile
from fastapi.responses import FileResponse

from backend.config import Settings
from backend.dependencies import get_db, get_settings
from backend.schemas import (
    CategoryCreate,
    CategoryOut,
    CategoryUpdate,
    ProductCreate,
    ProductOut,
    ProductUpdate,
    StatsOut,
)
from backend.services import product_service, stats_service

router = APIRouter(prefix="/products", tags=["Products"])


@router.post("", response_model=ProductOut, status_code=201, summary="Create a product")
def create_product(body: ProductCreate, conn=Depends(get_db)):
    return product_service.create_product(
        conn, body.name, body.description, sku=body.sku, image_url=body.image_url
    )


@router.get("", response_model=list[ProductOut], summary="List products")
def list_products(
    search: str | None = Query(None, max_length=100),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return product_service.list_products(conn, search=search, settings=settings)


@router.get("/{product_id}", response_model=ProductOut, summary="Get product details")
def get_product(product_id: int, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    return product_service.get_product(conn, product_id, settings=settings)


@router.patch("/{product_id}", response_model=ProductOut, summary="Update a product")
def update_product(product_id: int, body: ProductUpdate, conn=Depends(get_db)):
    return product_service.update_product(conn, product_id, body.model_dump(exclude_unset=True))


@router.delete("/{product_id}", status_code=204, summary="Delete a product (only when it has no data)")
def delete_product(product_id: int, conn=Depends(get_db)):
    product_service.delete_product(conn, product_id)
    return Response(status_code=204)


@router.get("/{product_id}/categories", response_model=list[CategoryOut], summary="List OK / defect categories")
def list_categories(product_id: int, conn=Depends(get_db)):
    return product_service.list_categories(conn, product_id)


@router.post("/{product_id}/categories", response_model=CategoryOut, status_code=201, summary="Add a category")
def create_category(product_id: int, body: CategoryCreate, conn=Depends(get_db)):
    return product_service.create_category(conn, product_id, body.name, body.description, body.is_ok)


@router.patch("/{product_id}/categories/{category_id}", response_model=CategoryOut, summary="Update a category")
def update_category(product_id: int, category_id: int, body: CategoryUpdate, conn=Depends(get_db)):
    return product_service.update_category(conn, product_id, category_id, body.model_dump(exclude_unset=True))


@router.delete("/{product_id}/categories/{category_id}", status_code=204, summary="Delete a category")
def delete_category(
    product_id: int,
    category_id: int,
    force: bool = Query(False),
    conn=Depends(get_db),
):
    product_service.delete_category(conn, product_id, category_id, force=force)
    return Response(status_code=204)


@router.get("/{product_id}/stats", response_model=StatsOut, summary="Statistics for one product")
def product_stats(product_id: int, conn=Depends(get_db), settings: Settings = Depends(get_settings)):
    return stats_service.get_stats(conn, product_id=product_id, settings=settings)


@router.post("/{product_id}/image", response_model=ProductOut, summary="Upload a product thumbnail photo")
def upload_product_image(
    product_id: int,
    file: UploadFile = File(...),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return product_service.save_product_image(conn, settings, product_id, file.filename, file.file)


@router.get("/{product_id}/image", summary="Serve the uploaded product thumbnail photo")
def get_product_image(
    product_id: int,
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    path, media_type = product_service.resolve_product_image(conn, settings, product_id)
    return FileResponse(path, media_type=media_type, content_disposition_type="inline")
