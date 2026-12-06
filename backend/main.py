"""FastAPI application factory.

Run from the project root:
    uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, get_settings
from backend.database.connection import connect
from backend.database.schema import initialize_database
from backend.error_handlers import register_error_handlers
from backend.logging_config import setup_logging
from backend.routes import api_router
from backend.services import filesystem_dataset_service, training_service

logger = logging.getLogger("app.main")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for folder in (
            settings.raw_dir, settings.annotated_dir, settings.processed_dir,
            settings.trained_models_dir, settings.inspection_results_dir, settings.reports_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)
        conn = connect(settings.database_path)
        try:
            initialize_database(conn)
            filesystem_dataset_service.sync_filesystem_datasets(conn, settings)
            training_service.reconcile_interrupted_jobs(conn)
        finally:
            conn.close()
        logger.info("application started", extra={"version": settings.app_version, "env": settings.environment})
        yield
        logger.info("application stopped")

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Backend for managing products, datasets and images for AI-based manufacturing defect inspection.",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        debug=settings.debug,
    )
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return response

    register_error_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
