"""FastAPI dependencies."""
from __future__ import annotations

from typing import Iterator

from fastapi import Request

from backend.config import Settings
from backend.database.connection import connect


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Iterator:
    conn = connect(request.app.state.settings.database_path)
    try:
        yield conn
    finally:
        conn.close()
