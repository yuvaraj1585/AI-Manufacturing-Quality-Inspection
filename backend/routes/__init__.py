from fastapi import APIRouter

from backend.routes import annotations, datasets, health, images, products, stats

api_router = APIRouter(prefix="/api")
for module in (health, products, datasets, images, annotations, stats):
    api_router.include_router(module.router)
