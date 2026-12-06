"""End-to-end integration tests for prediction, dataset preparation, training, and persistence."""
from __future__ import annotations

import hashlib
import io
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.database.connection import connect
from backend.database.schema import SCHEMA_VERSION, initialize_database
from backend.main import create_app
from backend.services import prediction_service, training_service
from backend.training.train_classifier import (
    TrainingConfig,
    TrainingResult,
    resolve_training_device,
    run_training,
    validate_dataset,
)
from tests.conftest import png_part


def _dummy_weights(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"FAKE_YOLO_WEIGHTS")
    return path


def _upload_and_annotate(
    client: TestClient,
    dataset_id: int,
    image_bytes: bytes,
    *,
    filename: str,
    result: str,
    category_id: int | None = None,
    sample_id: str | None = None,
) -> dict:
    data = {"sample_id": sample_id} if sample_id else {}
    up = client.post(
        f"/api/datasets/{dataset_id}/images",
        data=data,
        files={"file": png_part(image_bytes, filename)},
    )
    assert up.status_code == 201, up.text
    img = up.json()

    annotations = []
    if result == "NG":
        assert category_id is not None
        annotations.append(
            {"category_id": category_id, "x": 0.1, "y": 0.1, "width": 0.3, "height": 0.3}
        )
    ann = client.put(
        f"/api/images/{img['id']}/annotations",
        json={"result": result, "annotations": annotations},
    )
    assert ann.status_code == 200, ann.text
    return img


# ---------------------------------------------------------------------------
# 1. Prediction, Model Isolation, Validation & History Persistence
# ---------------------------------------------------------------------------

def test_product_specific_model_isolation_and_missing_weights(
    client, make_image, tmp_path, monkeypatch
):
    p1 = client.post("/api/products", json={"name": "Brake Disc", "sku": "BD-1"}).json()
    p2 = client.post("/api/products", json={"name": "Steel Pipe", "sku": "SP-1"}).json()

    w1 = _dummy_weights(tmp_path / "p1_best.pt")
    w2 = _dummy_weights(tmp_path / "p2_best.pt")

    m1 = client.post(
        "/api/models",
        json={"product_id": p1["id"], "name": "brake-cls", "file_path": str(w1), "version": "1"},
    ).json()
    m2 = client.post(
        "/api/models",
        json={"product_id": p2["id"], "name": "pipe-cls", "file_path": str(w2), "version": "1"},
    ).json()

    assert client.post(f"/api/models/{m1['id']}/activate").status_code == 200
    assert client.post(f"/api/models/{m2['id']}/activate").status_code == 200

    # Activating p2's model must keep p1's model active
    assert client.get(f"/api/models/active?product_id={p1['id']}").json()["id"] == m1["id"]
    assert client.get(f"/api/models/active?product_id={p2['id']}").json()["id"] == m2["id"]

    seen_weights: list[Path] = []

    def fake_predict(weights_path: Path, _img: Path):
        seen_weights.append(Path(weights_path))
        return {
            "predicted_class": "good",
            "confidence": 0.91,
            "probabilities": {"good": 0.91, "defective": 0.09},
            "class_names": ["defective", "good"],
        }

    monkeypatch.setattr("backend.services.prediction_service.predict_on_file", fake_predict)

    img = make_image("PNG")
    r1 = client.post(
        "/api/inspections",
        data={"product_id": str(p1["id"])},
        files={"file": png_part(img, "disc.png")},
    )
    assert r1.status_code == 201, r1.text
    r2 = client.post(
        "/api/inspections",
        data={"product_id": str(p2["id"])},
        files={"file": png_part(img, "pipe.png")},
    )
    assert r2.status_code == 201, r2.text

    assert seen_weights[0].resolve() == w1.resolve()
    assert seen_weights[1].resolve() == w2.resolve()

    # Delete p1 weights on disk -> must fail explicitly, never fall back to p2's model
    w1.unlink()
    failed = client.post(
        "/api/inspections",
        data={"product_id": str(p1["id"])},
        files={"file": png_part(img, "disc2.png")},
    )
    assert failed.status_code == 422
    assert failed.json()["error"]["code"] == "model_file_missing"


def test_inspection_rejects_corrupted_or_disguised_images(client, oil_filter, make_image, tmp_path):
    pid = oil_filter["id"]
    w = _dummy_weights(tmp_path / "best.pt")
    m = client.post(
        "/api/models",
        json={"product_id": pid, "name": "part-cls", "file_path": str(w), "version": "1"},
    ).json()
    assert client.post(f"/api/models/{m['id']}/activate").status_code == 200

    # Empty file
    empty_resp = client.post(
        "/api/inspections",
        data={"product_id": str(pid)},
        files={"file": png_part(b"", "empty.png")},
    )
    assert empty_resp.status_code == 400
    assert empty_resp.json()["error"]["code"] == "invalid_image"

    # GIF disguised as PNG
    gif_buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(gif_buf, format="GIF")
    disguised_resp = client.post(
        "/api/inspections",
        data={"product_id": str(pid)},
        files={"file": png_part(gif_buf.getvalue(), "fake.png")},
    )
    assert disguised_resp.status_code == 415
    assert disguised_resp.json()["error"]["code"] == "unsupported_file_type"


def test_inspection_history_persists_class_confidence_and_survives_restart(
    settings, client, oil_filter, make_image, tmp_path, monkeypatch
):
    pid = oil_filter["id"]
    w = _dummy_weights(tmp_path / "best.pt")
    m = client.post(
        "/api/models",
        json={"product_id": pid, "name": "persist-cls", "file_path": str(w), "version": "3"},
    ).json()
    assert client.post(f"/api/models/{m['id']}/activate").status_code == 200

    monkeypatch.setattr(
        "backend.services.prediction_service.predict_on_file",
        lambda _w, _img: {
            "predicted_class": "Crack",
            "confidence": 0.8425,
            "probabilities": {"Crack": 0.8425, "good": 0.1575},
            "class_names": ["Crack", "good"],
        },
    )

    created = client.post(
        "/api/inspections",
        data={"product_id": str(pid)},
        files={"file": png_part(make_image("PNG"), "crack_sample.png")},
    )
    assert created.status_code == 201, created.text
    rec_id = created.json()["id"]

    # Simulate backend server restart by clearing caches and creating a new FastAPI app on same DB
    prediction_service._model_cache.clear()
    training_service._jobs.clear()

    with TestClient(create_app(settings)) as restarted_client:
        hist = restarted_client.get(f"/api/inspections?product_id={pid}")
        assert hist.status_code == 200
        items = hist.json()["items"]
        assert len(items) == 1
        item = items[0]
        assert item["id"] == rec_id
        assert item["result"] == "NG"
        assert item["predicted_class"] == "Crack"
        assert item["confidence"] == pytest.approx(0.8425)
        assert item["probabilities"] == {"Crack": 0.8425, "good": 0.1575}
        assert item["trained_model_id"] == m["id"]
        assert item["model_name"] == "persist-cls"
        assert item["model_version"] == "3"
        assert item["defect_category_name"] == "Crack"
        assert item["inspected_at"]

        single = restarted_client.get(f"/api/inspections/{rec_id}")
        assert single.status_code == 200
        assert single.json()["predicted_class"] == "Crack"
        assert single.json()["probabilities"] == {"Crack": 0.8425, "good": 0.1575}


# ---------------------------------------------------------------------------
# 2. Dataset-to-Training Compatibility & Multi-Class Preparation
# ---------------------------------------------------------------------------

def test_db_dataset_validation_rejects_unusable_datasets(client, oil_filter, make_image):
    pid = oil_filter["id"]
    ds = client.post("/api/datasets", json={"product_id": pid, "name": "Validation Batch"}).json()

    # Empty dataset -> invalid
    empty_val = client.post(
        "/api/training/validate-dataset",
        params={"product_id": pid, "dataset_id": ds["id"]},
    )
    assert empty_val.status_code == 200
    assert empty_val.json()["valid"] is False
    assert any("no images" in e.lower() for e in empty_val.json()["errors"])

    # Unlabelled image -> invalid with clear count
    client.post(
        f"/api/datasets/{ds['id']}/images",
        files={"file": png_part(make_image("PNG", color=(1, 1, 1)), "u1.png")},
    )
    unlabelled_val = client.post(
        "/api/training/validate-dataset",
        params={"product_id": pid, "dataset_id": ds["id"]},
    )
    assert unlabelled_val.status_code == 200
    assert unlabelled_val.json()["valid"] is False
    assert any("unlabelled" in e.lower() for e in unlabelled_val.json()["errors"])


def test_db_dataset_multiclass_prep_preserves_raw_and_prevents_leakage(
    settings, client, oil_filter, make_image, raw_path
):
    pid = oil_filter["id"]
    cats = client.get(f"/api/products/{pid}/categories").json()
    scratch_id = next(c["id"] for c in cats if c["name"] == "Scratch")
    crack_id = next(c["id"] for c in cats if c["name"] == "Crack")

    ds = client.post("/api/datasets", json={"product_id": pid, "name": "MultiClass Batch"}).json()

    # Upload 3 good images (2 sharing sample_id), 2 Scratch, 2 Crack
    raw_hashes: dict[int, str] = {}
    g1 = _upload_and_annotate(
        client, ds["id"], make_image("PNG", color=(10, 200, 10)),
        filename="g1.png", result="OK", sample_id="PART-OK-1",
    )
    g2 = _upload_and_annotate(
        client, ds["id"], make_image("PNG", color=(15, 205, 15)),
        filename="g2.png", result="OK", sample_id="PART-OK-1",
    )
    g3 = _upload_and_annotate(
        client, ds["id"], make_image("PNG", color=(20, 210, 20)),
        filename="g3.png", result="OK", sample_id="PART-OK-2",
    )
    s1 = _upload_and_annotate(
        client, ds["id"], make_image("PNG", color=(200, 10, 10)),
        filename="s1.png", result="NG", category_id=scratch_id, sample_id="PART-S-1",
    )
    s2 = _upload_and_annotate(
        client, ds["id"], make_image("PNG", color=(210, 15, 15)),
        filename="s2.png", result="NG", category_id=scratch_id, sample_id="PART-S-2",
    )
    c1 = _upload_and_annotate(
        client, ds["id"], make_image("PNG", color=(200, 200, 10)),
        filename="c1.png", result="NG", category_id=crack_id, sample_id="PART-C-1",
    )
    c2 = _upload_and_annotate(
        client, ds["id"], make_image("PNG", color=(210, 210, 15)),
        filename="c2.png", result="NG", category_id=crack_id, sample_id="PART-C-2",
    )

    for img in (g1, g2, g3, s1, s2, c1, c2):
        raw_hashes[img["id"]] = hashlib.sha256(raw_path(img["id"]).read_bytes()).hexdigest()

    val = client.post(
        "/api/training/validate-dataset",
        params={"product_id": pid, "dataset_id": ds["id"], "label_mode": "category"},
    )
    assert val.status_code == 200, val.text
    vdata = val.json()
    assert vdata["valid"] is True
    assert set(vdata["class_names"]) == {"good", "Scratch", "Crack"}
    for cls in ("good", "Scratch", "Crack"):
        assert vdata["split_counts"]["train"][cls] >= 1
        assert vdata["split_counts"]["val"][cls] >= 1

    # Start training from DB dataset with mocked run_training
    captured_dirs: list[Path] = []

    def fake_run_training(config, settings=None, progress_callback=None):
        ds_dir = Path(config.dataset_dir)
        captured_dirs.append(ds_dir)
        assert validate_dataset(ds_dir).valid is True
        if progress_callback:
            progress_callback("[1/5] Validating dataset structure...")
            progress_callback("  Epoch 1/2 · loss=0.3120 · val_loss=0.2210 · acc_top1=92.5%")
            progress_callback("  Epoch 2/2 · loss=0.1450 · val_loss=0.1180 · acc_top1=96.0%")
        weights = _dummy_weights(Path(settings.trained_models_dir) / config.product_slug / "run_test" / "train" / "weights" / "best.pt")
        return TrainingResult(
            status="completed",
            run_dir=str(weights.parent.parent.parent),
            best_model_path=str(weights),
            metrics={
                "metrics/accuracy_top1": 0.96,
                "metrics/accuracy_top5": 1.0,
                "train_loss": 0.145,
                "val_loss": 0.118,
                "epochs_completed": 2,
            },
            class_names=["Crack", "Scratch", "good"],
            duration_seconds=4.2,
            started_at="2026-12-03T10:00:00Z",
            finished_at="2026-12-03T10:00:04Z",
        )

    with patch("backend.services.training_service.run_training", side_effect=fake_run_training):
        resp = client.post(
            "/api/training/jobs",
            json={
                "product_id": pid,
                "dataset_id": ds["id"],
                "label_mode": "category",
                "model_name": "yolov8n-cls",
                "epochs": 2,
                "batch_size": 2,
            },
        )
        assert resp.status_code == 202, resp.text
        job = resp.json()
        assert job["dataset_id"] == ds["id"]
        assert job["dataset_name"] == ds["name"]

        state = training_service._jobs[job["id"]]
        state.thread.join(timeout=5)

    # Raw files remain untouched
    for img_id, orig_hash in raw_hashes.items():
        p = raw_path(img_id)
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == orig_hash

    # Verify g1 and g2 (shared sample_id PART-OK-1) landed in the same split
    prep_dir = captured_dirs[0]
    g1_splits = [p.parts[-3] for p in prep_dir.rglob(g1["stored_filename"])]
    g2_splits = [p.parts[-3] for p in prep_dir.rglob(g2["stored_filename"])]
    assert len(g1_splits) == 1 and g1_splits == g2_splits

    # Verify job, metrics, and registered (inactive) model
    job_detail = client.get(f"/api/training/jobs/{job['id']}").json()
    assert job_detail["status"] == "completed"
    assert job_detail["model_id"] is not None
    assert job_detail["metrics"]["train_loss"] == pytest.approx(0.145)
    assert job_detail["metrics"]["val_loss"] == pytest.approx(0.118)
    assert any("Epoch 2/2" in m for m in job_detail["progress_messages"])

    models = client.get(f"/api/models?product_id={pid}").json()
    assert len(models) == 1
    assert models[0]["is_active"] is False

    # Activate and run inspection with it
    act = client.post(f"/api/models/{models[0]['id']}/activate?product_id={pid}")
    assert act.status_code == 200
    assert act.json()["is_active"] is True

    with patch(
        "backend.services.prediction_service.predict_on_file",
        return_value={
            "predicted_class": "Scratch",
            "confidence": 0.94,
            "probabilities": {"Scratch": 0.94, "Crack": 0.04, "good": 0.02},
            "class_names": ["Crack", "Scratch", "good"],
        },
    ):
        insp = client.post(
            "/api/inspections",
            data={"product_id": str(pid)},
            files={"file": png_part(make_image("PNG"), "inspect_scratch.png")},
        )
        assert insp.status_code == 201
        ibody = insp.json()
        assert ibody["result"] == "NG"
        assert ibody["predicted_class"] == "Scratch"
        assert ibody["trained_model_id"] == models[0]["id"]


# ---------------------------------------------------------------------------
# 3. Failed Training Safety & Server Restart Persistence
# ---------------------------------------------------------------------------

def test_failed_training_does_not_register_or_break_active_model(
    client, oil_filter, tmp_path
):
    pid = oil_filter["id"]
    existing_weights = _dummy_weights(tmp_path / "good_model.pt")
    existing = client.post(
        "/api/models",
        json={"product_id": pid, "name": "stable-cls", "file_path": str(existing_weights), "version": "1"},
    ).json()
    assert client.post(f"/api/models/{existing['id']}/activate").status_code == 200

    # Prepare valid filesystem dataset
    ds_dir = client.app.state.settings.project_root / "dataset" / oil_filter["slug"]
    for split in ("train", "val"):
        for cls in ("good", "defective"):
            d = ds_dir / split / cls
            d.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32)).save(d / "sample.jpg", "JPEG")

    # Case A: run_training fails
    with patch(
        "backend.services.training_service.run_training",
        return_value=TrainingResult(status="failed", error_message="Simulated CUDA OOM"),
    ):
        resp = client.post("/api/training/jobs", json={"product_id": pid})
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        training_service._jobs[job_id].thread.join(timeout=5)

    job = client.get(f"/api/training/jobs/{job_id}").json()
    assert job["status"] == "failed"
    assert "CUDA OOM" in job["error_message"]
    assert job["model_id"] is None

    # Active model must remain untouched
    active = client.get(f"/api/models/active?product_id={pid}").json()
    assert active["id"] == existing["id"]
    assert len(client.get(f"/api/models?product_id={pid}").json()) == 1


def test_training_jobs_survive_restart_and_interrupted_jobs_reconcile(
    settings, client, oil_filter, tmp_path
):
    pid = oil_filter["id"]
    ds_dir = settings.project_root / "dataset" / oil_filter["slug"]
    for split in ("train", "val"):
        for cls in ("good", "defective"):
            d = ds_dir / split / cls
            d.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32)).save(d / "sample.jpg", "JPEG")

    weights = _dummy_weights(tmp_path / "done.pt")
    with patch(
        "backend.services.training_service.run_training",
        return_value=TrainingResult(
            status="completed",
            run_dir=str(tmp_path / "run_done"),
            best_model_path=str(weights),
            metrics={"metrics/accuracy_top1": 0.93, "train_loss": 0.2, "val_loss": 0.25},
            duration_seconds=3.5,
        ),
    ):
        r = client.post("/api/training/jobs", json={"product_id": pid})
        assert r.status_code == 202
        completed_id = r.json()["id"]
        training_service._jobs[completed_id].thread.join(timeout=5)

    # Insert a simulated interrupted 'running' job directly in SQLite
    conn = connect(settings.database_path)
    try:
        ds_id = conn.execute("SELECT dataset_id FROM training_jobs WHERE id = ?", (completed_id,)).fetchone()[0]
        with conn:
            cur = conn.execute(
                "INSERT INTO training_jobs (product_id, dataset_id, status, architecture, progress_json) "
                "VALUES (?, ?, 'running', 'yolov8n-cls', ?)",
                (pid, ds_id, '["[1/5] Validating dataset structure..."]'),
            )
            interrupted_id = cur.lastrowid
    finally:
        conn.close()

    # Simulate fresh server startup
    training_service._jobs.clear()
    with TestClient(create_app(settings)) as restarted:
        done_job = restarted.get(f"/api/training/jobs/{completed_id}").json()
        assert done_job["status"] == "completed"
        assert done_job["metrics"]["metrics/accuracy_top1"] == pytest.approx(0.93)
        assert done_job["model_id"] is not None

        stale_job = restarted.get(f"/api/training/jobs/{interrupted_id}").json()
        assert stale_job["status"] == "failed"
        assert stale_job["current_stage"] == "interrupted"
        assert "restart" in (stale_job["error_message"] or "").lower()
        assert len(stale_job["progress_messages"]) >= 2

        # Product is no longer blocked from starting a new training job
        with patch(
            "backend.services.training_service.run_training",
            return_value=TrainingResult(status="failed", error_message="ok"),
        ):
            next_job = restarted.post("/api/training/jobs", json={"product_id": pid})
            assert next_job.status_code == 202
            training_service._jobs[next_job.json()["id"]].thread.join(timeout=5)


def test_schema_migration_preserves_existing_records(tmp_path):
    """Simulate a v3 database without new columns and verify non-destructive migration."""
    db_path = tmp_path / "legacy_v3.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            slug TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
            updated_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z'
        );
        CREATE TABLE datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
            updated_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z'
        );
        CREATE TABLE training_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL,
            dataset_id INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'completed',
            architecture TEXT,
            parameters_json TEXT,
            error_message TEXT,
            started_at TEXT,
            finished_at TEXT,
            created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
            updated_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z'
        );
        CREATE TABLE trained_models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL,
            training_job_id INTEGER,
            name TEXT NOT NULL,
            version TEXT NOT NULL DEFAULT '1',
            file_path TEXT NOT NULL,
            metrics_json TEXT,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z'
        );
        CREATE TABLE inspection_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL,
            trained_model_id INTEGER,
            image_path TEXT NOT NULL,
            result TEXT NOT NULL,
            defect_category_id INTEGER,
            confidence REAL,
            bbox_json TEXT,
            inspected_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
            created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z'
        );
        INSERT INTO products (id, name, slug) VALUES (1, 'Legacy Tyre', 'legacy-tyre');
        INSERT INTO datasets (id, product_id, name) VALUES (1, 1, 'Legacy Batch');
        INSERT INTO training_jobs (id, product_id, dataset_id, status, architecture)
            VALUES (1, 1, 1, 'completed', 'yolov8n-cls');
        INSERT INTO trained_models (id, product_id, training_job_id, name, version, file_path, is_active)
            VALUES (1, 1, 1, 'tyre-cls', '1', 'trained_models/tyre/best.pt', 1);
        INSERT INTO inspection_records (id, product_id, trained_model_id, image_path, result, confidence)
            VALUES (1, 1, 1, 'p1/img.jpg', 'OK', 0.99);
        """
    )
    conn.commit()
    conn.close()

    migrated = connect(db_path)
    try:
        initialize_database(migrated)
        assert migrated.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        insp_cols = {r[1] for r in migrated.execute("PRAGMA table_info(inspection_records)").fetchall()}
        job_cols = {r[1] for r in migrated.execute("PRAGMA table_info(training_jobs)").fetchall()}
        assert {"predicted_class", "probabilities_json"} <= insp_cols
        assert {
            "progress_json",
            "metrics_json",
            "run_dir",
            "best_model_path",
            "duration_seconds",
            "current_stage",
            "current_epoch",
            "total_epochs",
            "progress_pct",
            "train_loss",
            "val_loss",
            "val_accuracy",
        } <= job_cols

        # Existing record preserved
        row = migrated.execute("SELECT * FROM inspection_records WHERE id = 1").fetchone()
        assert row["result"] == "OK"
        assert row["confidence"] == pytest.approx(0.99)
    finally:
        migrated.close()


def test_training_device_resolution_and_empty_weights_protection(client, oil_filter, tmp_path):
    # Explicit cpu always resolves cleanly
    dev, note = resolve_training_device("cpu")
    assert dev == "cpu"
    assert "cpu" in note.lower()

    # Invalid device string is rejected before creating a job
    pid = oil_filter["id"]
    bad_dev = client.post(
        "/api/training/jobs",
        json={"product_id": pid, "device": "cuda:99"},
    )
    assert bad_dev.status_code == 422
    assert bad_dev.json()["error"]["code"] == "invalid_device"

    # Empty best.pt (0 bytes) must be treated as failure and NOT registered
    ds_dir = client.app.state.settings.project_root / "dataset" / oil_filter["slug"]
    for split in ("train", "val"):
        for cls in ("good", "defective"):
            d = ds_dir / split / cls
            d.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32)).save(d / "sample.jpg", "JPEG")

    empty_pt = tmp_path / "empty_best.pt"
    empty_pt.write_bytes(b"")

    with patch(
        "backend.services.training_service.run_training",
        return_value=TrainingResult(status="completed", best_model_path=str(empty_pt)),
    ):
        resp = client.post("/api/training/jobs", json={"product_id": pid, "epochs": 3})
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        training_service._jobs[job_id].thread.join(timeout=5)

    job = client.get(f"/api/training/jobs/{job_id}").json()
    assert job["status"] == "failed"
    assert job["current_stage"] == "failed"
    assert job["model_id"] is None
    assert client.get(f"/api/models?product_id={pid}").json() == []


def test_structured_epoch_progress_and_non_overwriting_registration(client, oil_filter, tmp_path):
    pid = oil_filter["id"]

    # Pre-existing active model must stay active after new training completes
    orig_weights = _dummy_weights(tmp_path / "orig_best.pt")
    orig_model = client.post(
        "/api/models",
        json={"product_id": pid, "name": "tyre-yolov8n-cls", "file_path": str(orig_weights), "version": "1"},
    ).json()
    assert client.post(f"/api/models/{orig_model['id']}/activate").status_code == 200

    ds_dir = client.app.state.settings.project_root / "dataset" / oil_filter["slug"]
    for split in ("train", "val"):
        for cls in ("good", "defective"):
            d = ds_dir / split / cls
            d.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32)).save(d / "sample.jpg", "JPEG")

    def fake_run_with_events(config, settings=None, progress_callback=None, event_callback=None):
        if event_callback:
            event_callback({"current_stage": "training", "current_epoch": 1, "total_epochs": 3, "progress_pct": 33.3, "train_loss": 0.42, "val_loss": 0.31, "val_accuracy": 0.88})
            event_callback({"current_stage": "training", "current_epoch": 2, "total_epochs": 3, "progress_pct": 66.7, "train_loss": 0.25, "val_loss": 0.21, "val_accuracy": 0.93})
            event_callback({"current_stage": "training", "current_epoch": 3, "total_epochs": 3, "progress_pct": 100.0, "train_loss": 0.15, "val_loss": 0.18, "val_accuracy": 0.95})
        if progress_callback:
            progress_callback("  Epoch 3/3 (100%) · train_loss=0.1500 · val_loss=0.1800 · val_acc=95.0%")
        w = _dummy_weights(tmp_path / "new_best.pt")
        return TrainingResult(
            status="completed",
            run_dir=str(tmp_path / "run_new"),
            best_model_path=str(w),
            metrics={"metrics/accuracy_top1": 0.95, "train_loss": 0.15, "val_loss": 0.18, "epochs_completed": 3},
            duration_seconds=6.1,
        )

    with patch("backend.services.training_service.run_training", side_effect=fake_run_with_events):
        resp = client.post("/api/training/jobs", json={"product_id": pid, "epochs": 3, "batch_size": 4})
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        training_service._jobs[job_id].thread.join(timeout=5)

    job = client.get(f"/api/training/jobs/{job_id}").json()
    assert job["status"] == "completed"
    assert job["current_stage"] == "completed"
    assert job["current_epoch"] == 3
    assert job["total_epochs"] == 3
    assert job["progress_pct"] == pytest.approx(100.0)
    assert job["train_loss"] == pytest.approx(0.15)
    assert job["val_loss"] == pytest.approx(0.18)
    assert job["val_accuracy"] == pytest.approx(0.95)
    assert job["model_id"] is not None

    # Original active model must remain active
    active = client.get(f"/api/models/active?product_id={pid}").json()
    assert active["id"] == orig_model["id"]
    listed = client.get(f"/api/models?product_id={pid}").json()
    assert len(listed) == 2

