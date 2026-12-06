"""Tests for YOLO classification training pipeline, service, and API."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from backend.config import Settings
from backend.training.train_classifier import (
    TrainingConfig,
    TrainingResult,
    _make_run_dir,
    run_training,
    validate_dataset,
)


# ---------------------------------------------------------------------------
# Helper to create a dummy classification dataset
# ---------------------------------------------------------------------------

def _create_mock_dataset(
    root: Path,
    splits=("train", "val", "test"),
    classes=("good", "defective"),
    images_per_class=2,
):
    for split in splits:
        for cls in classes:
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(images_per_class):
                img = Image.new("RGB", (64, 64), color=(100, 100, 100))
                img.save(d / f"img_{i}.jpg", "JPEG")
    return root


# ---------------------------------------------------------------------------
# 1. Dataset Validation Tests
# ---------------------------------------------------------------------------

def test_validate_dataset_valid(tmp_path):
    ds_dir = _create_mock_dataset(tmp_path / "tyre")
    check = validate_dataset(ds_dir)
    assert check.valid is True
    assert check.errors == []
    assert set(check.class_names) == {"defective", "good"}
    assert check.split_counts["train"]["good"] == 2
    assert check.split_counts["val"]["defective"] == 2


def test_validate_dataset_missing_dir(tmp_path):
    check = validate_dataset(tmp_path / "nonexistent")
    assert check.valid is False
    assert any("not found" in e.lower() for e in check.errors)


def test_validate_dataset_missing_split(tmp_path):
    ds_dir = tmp_path / "tyre"
    # Only create train, missing val
    d = ds_dir / "train" / "good"
    d.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64)).save(d / "img.jpg")

    check = validate_dataset(ds_dir)
    assert check.valid is False
    assert any("val/" in e for e in check.errors)


def test_validate_dataset_missing_class(tmp_path):
    ds_dir = tmp_path / "tyre"
    for s in ("train", "val"):
        d = ds_dir / s / "good"
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64)).save(d / "img.jpg")

    check = validate_dataset(ds_dir)
    assert check.valid is False
    assert any("defective" in e for e in check.errors)


# ---------------------------------------------------------------------------
# 2. Configuration Validation Tests
# ---------------------------------------------------------------------------

def test_training_config_valid():
    from backend.training import TrainingConfig as PkgTrainingConfig
    assert PkgTrainingConfig is TrainingConfig

    cfg = TrainingConfig(product_slug="tyre", dataset_dir="/dummy")
    assert cfg.validate() == []


def test_training_config_invalid():
    cfg = TrainingConfig(
        product_slug="",
        dataset_dir="/dummy",
        model_name="unsupported-model",
        image_size=10,  # too small
        epochs=0,
        batch_size=0,
        patience=-1,
    )
    errors = cfg.validate()
    assert len(errors) >= 5
    assert any("product_slug" in e for e in errors)
    assert any("model" in e.lower() for e in errors)
    assert any("image_size" in e for e in errors)
    assert any("epochs" in e for e in errors)
    assert any("batch_size" in e for e in errors)


# ---------------------------------------------------------------------------
# 3. Model Artifacts Directory & Saving Tests
# ---------------------------------------------------------------------------

def test_make_run_dir(tmp_path):
    models_dir = tmp_path / "trained_models"
    run1 = _make_run_dir(models_dir, "tyre")
    assert run1.exists()
    assert "tyre" in str(run1)

    # Next call should not collide
    run2 = _make_run_dir(models_dir, "tyre")
    assert run2.exists()
    assert run1 != run2


def test_run_training_invalid_config():
    cfg = TrainingConfig(product_slug="", dataset_dir="/dummy")
    res = run_training(cfg)
    assert res.status == "failed"
    assert "Invalid training configuration" in res.error_message


def test_run_training_missing_dataset(tmp_path):
    cfg = TrainingConfig(product_slug="tyre", dataset_dir=str(tmp_path / "nonexistent"))
    res = run_training(cfg)
    assert res.status == "failed"
    assert "Dataset validation failed" in res.error_message


def test_run_training_mocked_ultralytics(tmp_path):
    """Test successful run_training execution and artifact collection with mocked YOLO."""
    ds_dir = _create_mock_dataset(tmp_path / "tyre")
    models_dir = tmp_path / "trained_models"

    cfg = TrainingConfig(
        product_slug="tyre",
        dataset_dir=str(ds_dir),
        epochs=1,
        batch_size=2,
    )

    settings = Settings.from_env(tmp_path)

    # Mock YOLO
    mock_yolo_instance = MagicMock()

    def fake_train(**kwargs):
        # Create fake train directory and best.pt inside project/name
        proj = Path(kwargs["project"])
        weights_dir = proj / "train" / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / "best.pt").write_bytes(b"FAKE_WEIGHTS")
        (weights_dir / "last.pt").write_bytes(b"FAKE_WEIGHTS")

        results_csv = proj / "train" / "results.csv"
        results_csv.write_text(
            "epoch, train/loss, val/loss, metrics/accuracy_top1\n1, 0.25, 0.15, 0.95\n",
            encoding="utf-8",
        )
        fake_result = MagicMock()
        fake_result.results_dict = {"metrics/accuracy_top1": 0.95}
        return fake_result

    mock_yolo_instance.train.side_effect = fake_train

    with patch.dict("sys.modules", {"ultralytics": MagicMock()}):
        import ultralytics
        ultralytics.YOLO.return_value = mock_yolo_instance

        res = run_training(cfg, settings=settings)

        assert res.status == "completed"
        assert res.best_model_path != ""
        assert Path(res.best_model_path).exists()
        assert Path(res.run_dir).exists()
        assert (Path(res.run_dir) / "training_config.json").exists()
        assert (Path(res.run_dir) / "training_result.json").exists()
        assert "metrics_accuracy_top1" in res.metrics or "metrics/accuracy_top1" in res.metrics


# ---------------------------------------------------------------------------
# 4. API Endpoints & Job Status Tests
# ---------------------------------------------------------------------------

def test_api_validate_training_dataset(client, tmp_path):
    # 1. Create a product
    p_resp = client.post("/api/products", json={"name": "Automotive Tyre", "sku": "TYRE-01"})
    assert p_resp.status_code == 201
    prod = p_resp.json()

    # 2. Setup mock dataset in settings project_root / dataset / automotive-tyre
    settings = client.app.state.settings
    ds_dir = settings.project_root / "dataset" / prod["slug"]
    _create_mock_dataset(ds_dir)

    resp = client.post(f"/api/training/validate-dataset?product_id={prod['id']}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is True
    assert set(data["class_names"]) == {"good", "defective"}


def test_api_create_and_query_training_job(client, tmp_path):
    p_resp = client.post("/api/products", json={"name": "Industrial Tyre", "sku": "IND-TYRE"})
    prod = p_resp.json()

    settings = client.app.state.settings
    ds_dir = settings.project_root / "dataset" / prod["slug"]
    _create_mock_dataset(ds_dir)

    # Mock the background training to complete quickly
    with patch("backend.services.training_service.run_training") as mock_run:
        fake_result = TrainingResult(
            status="completed",
            run_dir=str(tmp_path / "run_01"),
            best_model_path=str(tmp_path / "best.pt"),
            metrics={"top1_accuracy": 0.98},
            duration_seconds=12.5,
        )
        Path(fake_result.best_model_path).write_bytes(b"MOCK_PT")
        mock_run.return_value = fake_result

        # Create training job
        job_resp = client.post(
            "/api/training/jobs",
            json={
                "product_id": prod["id"],
                "model_name": "yolov8n-cls",
                "epochs": 10,
                "batch_size": 8,
            },
        )
        assert job_resp.status_code == 202
        job_data = job_resp.json()
        assert job_data["product_id"] == prod["id"]
        assert job_data["status"] in ("pending", "running")
        job_id = job_data["id"]

        # List jobs
        list_resp = client.get("/api/training/jobs", params={"product_id": prod["id"]})
        assert list_resp.status_code == 200
        assert len(list_resp.json()) >= 1

        # Query single job
        get_resp = client.get(f"/api/training/jobs/{job_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["id"] == job_id


def test_api_training_job_conflict(client):
    p_resp = client.post("/api/products", json={"name": "Bicycle Tyre", "sku": "BIKE-01"})
    prod = p_resp.json()

    settings = client.app.state.settings
    ds_dir = settings.project_root / "dataset" / prod["slug"]
    _create_mock_dataset(ds_dir)

    # Hold background thread open deterministically until the conflict check completes
    import threading
    started = threading.Event()
    release = threading.Event()

    def _blocking_train(*args, **kwargs):
        started.set()
        release.wait(timeout=5)
        return TrainingResult(status="failed", error_message="Stopped by test")

    with patch("backend.services.training_service.run_training", side_effect=_blocking_train):
        res1 = client.post("/api/training/jobs", json={"product_id": prod["id"]})
        assert res1.status_code == 202
        assert started.wait(timeout=2)

        try:
            # Second job for same product should return 409 Conflict
            res2 = client.post("/api/training/jobs", json={"product_id": prod["id"]})
            assert res2.status_code == 409
            assert res2.json()["error"]["code"] == "training_job_active"
        finally:
            release.set()


def test_background_training_handles_none_result(client):
    p_resp = client.post("/api/products", json={"name": "Valve Body", "sku": "VALVE-01"})
    prod = p_resp.json()

    settings = client.app.state.settings
    ds_dir = settings.project_root / "dataset" / prod["slug"]
    _create_mock_dataset(ds_dir)

    from backend.services import training_service

    with patch("backend.services.training_service.run_training", return_value=None):
        res = client.post("/api/training/jobs", json={"product_id": prod["id"]})
        assert res.status_code == 202
        job_id = res.json()["id"]

        state = training_service._jobs.get(job_id)
        if state and state.thread:
            state.thread.join(timeout=5)

    job = client.get(f"/api/training/jobs/{job_id}").json()
    assert job["status"] == "failed"
    assert "invalid result" in (job["error_message"] or "").lower()
