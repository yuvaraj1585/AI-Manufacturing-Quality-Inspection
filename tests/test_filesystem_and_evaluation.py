"""Tests for filesystem dataset integration, model deactivation/evaluation, and inspection filtering."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from PIL import Image

from backend.database.connection import connect
from backend.database.schema import SCHEMA_VERSION, initialize_database
from backend.errors import ConflictError, ValidationFailed
from backend.services import (
    dataset_service,
    dataset_validation_service,
    evaluation_service,
    filesystem_dataset_service,
    image_service,
    model_service,
    prediction_service,
    product_service,
    split_service,
    stats_service,
    training_service,
)


def _create_fs_dataset(root: Path) -> Path:
    counts = {
        ("train", "good"): 3,
        ("train", "defective"): 4,
        ("val", "good"): 2,
        ("val", "defective"): 2,
        ("test", "good"): 1,
        ("test", "defective"): 2,
    }
    for (split, cls), n in counts.items():
        d = root / split / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            Image.new("RGB", (64, 64), color=(10 + i * 10, 50, 80)).save(d / f"{cls}_{i}.jpg", "JPEG")
    return root


def test_filesystem_dataset_sync_validation_gallery_and_safety(settings, tmp_path):
    conn = connect(settings.database_path)
    try:
        initialize_database(conn)
        prod = product_service.create_product(conn, "Tyre", "Automotive tyre", sku="TYRE-001")
        ds_dir = _create_fs_dataset(settings.project_root / "dataset" / "tyre")

        # Sync discovers dataset/tyre automatically and prevents duplicates on re-sync
        created = filesystem_dataset_service.sync_filesystem_datasets(conn, settings)
        assert len(created) == 1
        assert filesystem_dataset_service.sync_filesystem_datasets(conn, settings) == []

        # Manual duplicate registration is rejected with ConflictError
        with pytest.raises(ConflictError):
            filesystem_dataset_service.register_filesystem_dataset(
                conn, settings, prod["id"], "dataset/tyre", name="Duplicate Tyre"
            )

        datasets = dataset_service.list_datasets(conn, prod["id"], settings=settings)
        assert len(datasets) == 1
        ds = datasets[0]
        assert ds["source_type"] == "filesystem"
        assert ds["is_read_only"] is True
        assert ds["image_count"] == 14
        assert ds["splits"] == {"train": 7, "val": 4, "test": 3}
        assert ds["class_counts"] == {"defective": 8, "good": 6}

        # Product counts reflect filesystem images
        prod_loaded = product_service.get_product(conn, prod["id"], settings=settings)
        assert prod_loaded["image_count"] == 14
        assert prod_loaded["filesystem_image_count"] == 14
        assert prod_loaded["uploaded_image_count"] == 0

        # Validation report, consistency, and split preview work for filesystem datasets
        val_report = dataset_validation_service.validate_dataset(conn, settings, ds["id"])
        assert val_report["status"] == "READY"
        assert val_report["summary"]["total_images"] == 14
        assert val_report["splits"] == {"train": 7, "val": 4, "test": 3}

        cons = image_service.consistency_check(conn, settings, ds["id"])
        assert cons["consistent"] is True
        assert cons["records_checked"] == 14

        sp = split_service.preview_split(conn, ds["id"], settings=settings)
        assert sp["total_images"] == 14
        assert sp["groups_spanning_multiple_splits"] == 0

        # Gallery search returns filesystem images with split/class filters & safe thumbnails
        gal = image_service.search_images(conn, settings=settings, dataset_id=ds["id"], split="test", class_label="defective")
        assert gal["total"] == 2
        item = gal["items"][0]
        assert item["source_type"] == "filesystem"
        assert item["read_only"] is True
        assert item["split"] == "test"
        assert item["class_label"] == "defective"
        thumb = filesystem_dataset_service.fs_thumbnail_path(
            settings, prod["id"], ds["id"], ds_dir, item["fs_token"], 128
        )
        assert thumb.is_file()

        # Path traversal in token is rejected
        bad_token = filesystem_dataset_service.encode_fs_token("../secret.jpg")
        with pytest.raises(ValidationFailed):
            filesystem_dataset_service.resolve_fs_image_path(ds_dir, bad_token)

        # Uploads into read-only filesystem dataset are rejected
        import io
        buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, "PNG")
        buf.seek(0)
        with pytest.raises(ConflictError):
            image_service.upload_single(conn, settings, ds["id"], "new.png", buf)

        # Stats reflect filesystem images accurately
        stats = stats_service.get_stats(conn, settings=settings)
        assert stats["total_images"] == 14
        assert stats["filesystem_images"] == 14
        assert stats["uploaded_images"] == 0
        assert stats["split_distribution"] == {"train": 7, "val": 4, "test": 3}
        assert stats["class_distribution"] == {"defective": 8, "good": 6}

        # Deleting/unlinking filesystem dataset removes DB row only, never disk files
        dataset_service.delete_dataset(conn, settings, ds["id"])
        assert dataset_service.list_datasets(conn, prod["id"], settings=settings) == []
        assert (ds_dir / "train" / "good" / "good_0.jpg").is_file()
    finally:
        conn.close()


def test_model_deactivation_evaluation_curves_and_migration(settings, tmp_path):
    # Create a legacy v5 database with __training__tyre and verify safe v6 migration
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.database_path))
    conn.row_factory = sqlite3.Row
    initialize_database(conn)
    conn.execute(
        "INSERT INTO products (id, name, slug, description) VALUES (2, 'Tyre', 'tyre', 'Tyre inspection')"
    )
    conn.execute(
        "INSERT INTO datasets (id, product_id, name, description) VALUES (2, 2, '__training__tyre', 'Legacy fs ref')"
    )
    conn.commit()
    conn.close()

    conn = connect(settings.database_path)
    try:
        initialize_database(conn)
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        migrated_ds = dataset_service.get_dataset(conn, 2, settings)
        assert migrated_ds["source_type"] == "filesystem"
        assert migrated_ds["is_read_only"] is True
        assert migrated_ds["source_path"] == "dataset/tyre"

        # Create model run directory with results.csv and evaluation_results.json
        run_dir = settings.trained_models_dir / "tyre" / "run_test_1"
        weights = run_dir / "train" / "weights" / "best.pt"
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_bytes(b"MOCK_WEIGHTS")
        (run_dir / "train" / "results.csv").write_text(
            "epoch,time,train/loss,metrics/accuracy_top1,metrics/accuracy_top5,val/loss,lr/pg0\n"
            "1,10.0,0.40,0.90,1.0,0.20,0.001\n"
            "2,20.0,0.15,0.965,1.0,0.10,0.001\n",
            encoding="utf-8",
        )
        eval_dir = run_dir / "evaluation"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "evaluation_results.json").write_text(
            json.dumps({
                "total_images_evaluated": 170,
                "class_names": ["defective", "good"],
                "class_counts": {"defective": 87, "good": 83},
                "test_accuracy": 0.9411764705882353,
                "macro_f1": 0.9409722222222222,
                "confusion_matrix": {"labels": ["defective", "good"], "values": [[85, 2], [8, 75]]},
                "classification_report": {
                    "defective": {"precision": 0.914, "recall": 0.977, "f1-score": 0.944, "support": 87},
                    "good": {"precision": 0.974, "recall": 0.904, "f1-score": 0.938, "support": 83},
                    "macro avg": {"precision": 0.944, "recall": 0.940, "f1-score": 0.941, "support": 170},
                },
            }),
            encoding="utf-8",
        )

        m = model_service.register_model(
            conn, 2, "tyre-yolov8s-cls", str(weights), version="1",
            metrics={"metrics/accuracy_top1": 0.965, "train_loss": 0.15, "val_loss": 0.10},
            settings=settings,
        )
        assert m["val_accuracy"] == pytest.approx(0.965)
        assert m["test_accuracy"] == pytest.approx(0.9411764705882353)
        assert m["macro_f1"] == pytest.approx(0.9409722222222222)
        assert m["has_test_evaluation"] is True
        assert m["has_training_curves"] is True

        # Activate and deactivate
        act = model_service.activate_model(conn, 2, m["id"], settings=settings)
        assert act["is_active"] is True
        deact = model_service.deactivate_model(conn, 2, m["id"], settings=settings)
        assert deact["is_active"] is False

        # Evaluation loader returns curves & confusion matrix
        ev = evaluation_service.load_model_evaluation(deact, settings)
        assert len(ev["training_curves"]) == 2
        assert ev["test_evaluation"]["confusion_matrix"]["values"] == [[85, 2], [8, 75]]
    finally:
        conn.close()
