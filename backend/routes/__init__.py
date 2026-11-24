from fastapi import APIRouter

from backend.routes import datasets, health, images, products, stats

api_router = APIRouter(prefix="/api")
for module in (health, products, datasets, images, stats):
    api_router.include_router(module.router)
