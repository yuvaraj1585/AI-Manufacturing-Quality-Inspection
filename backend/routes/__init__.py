from fastapi import APIRouter

from backend.routes import (
    annotations,
    datasets,
    health,
    images,
    inspections,
    models,
    products,
    stats,
    training,
)

api_router = APIRouter(prefix="/api")
for module in (health, products, datasets, images, annotations, stats, training, models, inspections):
    api_router.include_router(module.router)
