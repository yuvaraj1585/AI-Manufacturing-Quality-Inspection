import os

os.environ.setdefault("LOG_TO_FILE", "false")  # keep test runs from writing logs/ in the project

import dataclasses
import io
import sqlite3

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app


@pytest.fixture()
def settings(tmp_path):
    """Isolated settings: temp database and temp dataset folders. Real data is never touched."""
    base = Settings.from_env(tmp_path)
    return dataclasses.replace(base, log_to_file=False, max_upload_mb=0.05, max_batch_files=5)


@pytest.fixture()
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture()
def make_image():
    def _make(fmt="PNG", size=(64, 48), color=(200, 30, 30)) -> bytes:
        buffer = io.BytesIO()
        Image.new("RGB", size, color).save(buffer, format=fmt)
        return buffer.getvalue()

    return _make


@pytest.fixture()
def oil_filter(client):
    """Create a test product with sample defect categories via the API."""
    resp = client.post(
        "/api/products",
        json={
            "name": "Test Industrial Component",
            "description": "Test product created by fixture",
            "sku": "TEST-001",
        },
    )
    assert resp.status_code == 201, resp.text
    product = resp.json()
    for name in ("Scratch", "Dent", "Crack"):
        cat_resp = client.post(
            f"/api/products/{product['id']}/categories",
            json={"name": name, "description": f"{name} defect", "is_ok": False},
        )
        assert cat_resp.status_code == 201, cat_resp.text
    return product


@pytest.fixture()
def dataset(client, oil_filter):
    response = client.post("/api/datasets", json={"product_id": oil_filter["id"], "name": "Batch 1"})
    assert response.status_code == 201, response.text
    return response.json()


def png_part(data: bytes, name="part.png"):
    return (name, data, "image/png")


@pytest.fixture()
def raw_path(settings):
    """Resolve an image id to its file on disk.

    ``relative_path`` is an internal detail and deliberately absent from the public API,
    so tests read it straight from the test database instead.
    """

    def _resolve(image_id: int):
        conn = sqlite3.connect(settings.database_path)
        try:
            row = conn.execute("SELECT relative_path FROM dataset_images WHERE id = ?", (image_id,)).fetchone()
        finally:
            conn.close()
        assert row is not None, f"image {image_id} has no database record"
        return settings.raw_dir / row[0]

    return _resolve
