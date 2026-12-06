from __future__ import annotations

import sqlite3

from backend.database import annotations as annotation_repo
from backend.database.connection import connect
from backend.services import dataset_validation_service
from tests.conftest import png_part


def _upload(client, dataset, make_image, *, color=(200, 30, 30), sample_id=None, name="part.png"):
    data = {"sample_id": sample_id} if sample_id is not None else {}
    response = client.post(
        f"/api/datasets/{dataset['id']}/images",
        files={"file": png_part(make_image(color=color), name=name)},
        data=data,
    )
    assert response.status_code == 201, response.text
    return response.json()


def _defect_categories(client, product_id):
    categories = client.get(f"/api/products/{product_id}/categories").json()
    return [c for c in categories if not c["is_ok"]]


def _ok_category(client, product_id):
    categories = client.get(f"/api/products/{product_id}/categories").json()
    return next(c for c in categories if c["is_ok"])


def _annotate_ok(client, image_id):
    res = client.put(f"/api/images/{image_id}/annotations", json={"result": "OK", "annotations": []})
    assert res.status_code == 200, res.text


def _annotate_ng(client, image_id, category_id, box=None):
    box = box or {"category_id": category_id, "x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}
    res = client.put(f"/api/images/{image_id}/annotations", json={"result": "NG", "annotations": [box]})
    assert res.status_code == 200, res.text


def test_valid_ok_images_dataset_is_ready(client, dataset, make_image):
    for idx in range(10):
        img = _upload(client, dataset, make_image, color=(10 + idx, 20, 30), sample_id=f"S-{idx}")
        _annotate_ok(client, img["id"])

    res = client.post(f"/api/datasets/{dataset['id']}/validate")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "READY"
    assert body["ready_for_export"] is True
    assert body["errors"] == []
    assert body["summary"] == {
        "total_images": 10,
        "ok_images": 10,
        "ng_images": 0,
        "unlabelled_images": 0,
        "needs_review_images": 0,
        "total_annotations": 0,
    }
    assert body["splits"]["train"] + body["splits"]["val"] + body["splits"]["test"] == 10
    assert body["splits"]["train"] == 7
    assert body["splits"]["val"] == 2
    assert body["splits"]["test"] == 1
    assert [c["class_id"] for c in body["categories"]] == list(range(len(body["categories"])))

    cached = client.get(f"/api/datasets/{dataset['id']}/validation")
    assert cached.status_code == 200
    assert cached.json()["validated_at"] == body["validated_at"]


def test_valid_ng_images_and_boxes_dataset_is_ready(client, dataset, make_image, settings):
    cats = _defect_categories(client, dataset["product_id"])
    for idx in range(10):
        img = _upload(client, dataset, make_image, color=(50 + idx, 60, 70), sample_id=f"NG-{idx}")
        _annotate_ng(client, img["id"], cats[idx % 2]["id"])

    res = client.post(f"/api/datasets/{dataset['id']}/validate")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "READY"
    assert body["ready_for_export"] is True
    assert body["summary"]["ng_images"] == 10
    assert body["summary"]["total_annotations"] == 10
    assert body["categories"][0]["annotation_count"] == 5
    assert body["categories"][1]["annotation_count"] == 5

    conn = connect(settings.database_path)
    try:
        bulk = annotation_repo.get_for_dataset(conn, dataset["id"])
        assert len(bulk) == 10
        assert all(len(item["annotations"]) == 1 for item in bulk)
    finally:
        conn.close()


def test_ng_image_without_boxes_fails_validation(client, dataset, make_image, settings):
    img = _upload(client, dataset, make_image, sample_id="S-1")
    cats = _defect_categories(client, dataset["product_id"])
    _annotate_ng(client, img["id"], cats[0]["id"])

    conn = connect(settings.database_path)
    try:
        with conn:
            conn.execute("DELETE FROM image_annotations")
    finally:
        conn.close()

    body = client.post(f"/api/datasets/{dataset['id']}/validate").json()
    assert body["status"] == "NOT_READY"
    assert body["ready_for_export"] is False
    assert any(e["code"] == "ng_without_boxes" and e["image_id"] == img["id"] for e in body["errors"])


def test_ok_image_with_boxes_fails_validation(client, dataset, make_image, settings):
    img = _upload(client, dataset, make_image, sample_id="S-1")
    cats = _defect_categories(client, dataset["product_id"])
    _annotate_ok(client, img["id"])

    conn = connect(settings.database_path)
    try:
        with conn:
            set_id = conn.execute(
                "SELECT id FROM image_annotation_sets WHERE image_id = ?", (img["id"],)
            ).fetchone()["id"]
            conn.execute(
                "INSERT INTO image_annotations (set_id, category_id, x, y, width, height) VALUES (?, ?, 0.1, 0.1, 0.2, 0.2)",
                (set_id, cats[0]["id"]),
            )
    finally:
        conn.close()

    body = client.post(f"/api/datasets/{dataset['id']}/validate").json()
    assert body["status"] == "NOT_READY"
    assert body["ready_for_export"] is False
    assert any(e["code"] == "ok_with_boxes" and e["image_id"] == img["id"] for e in body["errors"])


def test_unlabelled_images_are_reported_and_excluded_from_splits(client, dataset, make_image):
    ok_img = _upload(client, dataset, make_image, color=(10, 10, 10), sample_id="S-1")
    _annotate_ok(client, ok_img["id"])
    unlabelled = _upload(client, dataset, make_image, color=(20, 20, 20), sample_id="S-2")

    body = client.post(f"/api/datasets/{dataset['id']}/validate").json()
    assert body["status"] == "NOT_READY"
    assert body["ready_for_export"] is False
    assert body["summary"]["unlabelled_images"] == 1
    assert body["summary"]["ok_images"] == 1
    assert body["splits"]["train"] + body["splits"]["val"] + body["splits"]["test"] == 1
    assert any(e["code"] == "unlabelled_image" and e["image_id"] == unlabelled["id"] for e in body["errors"])


def test_needs_review_images_are_reported_and_excluded_from_splits(client, dataset, make_image):
    ok_img = _upload(client, dataset, make_image, color=(10, 10, 10), sample_id="S-1")
    _annotate_ok(client, ok_img["id"])
    review_img = _upload(client, dataset, make_image, color=(30, 30, 30), sample_id="S-2")
    client.patch(f"/api/images/{review_img['id']}", json={"label_status": "needs_review"})

    body = client.post(f"/api/datasets/{dataset['id']}/validate").json()
    assert body["status"] == "NOT_READY"
    assert body["ready_for_export"] is False
    assert body["summary"]["needs_review_images"] == 1
    assert body["splits"]["train"] + body["splits"]["val"] + body["splits"]["test"] == 1
    assert any(e["code"] == "needs_review_image" and e["image_id"] == review_img["id"] for e in body["errors"])


def test_missing_image_file_fails_validation(client, dataset, make_image, raw_path):
    img = _upload(client, dataset, make_image, sample_id="S-1")
    _annotate_ok(client, img["id"])
    raw_path(img["id"]).unlink()

    body = client.post(f"/api/datasets/{dataset['id']}/validate").json()
    assert body["status"] == "NOT_READY"
    assert body["ready_for_export"] is False
    assert any(e["code"] == "missing_file" and e["image_id"] == img["id"] for e in body["errors"])


def test_invalid_bbox_coordinates_fail_validation(client, dataset, make_image, settings, monkeypatch):
    img = _upload(client, dataset, make_image, sample_id="S-1")
    cats = _defect_categories(client, dataset["product_id"])
    _annotate_ng(client, img["id"], cats[0]["id"])

    monkeypatch.setattr(
        annotation_repo,
        "get_for_dataset",
        lambda conn, ds_id: [{
            "id": 1,
            "image_id": img["id"],
            "result": "NG",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "annotations": [{
                "id": 1,
                "category_id": cats[0]["id"],
                "category_name": cats[0]["name"],
                "x": 0.9,
                "y": 0.1,
                "width": 0.3,
                "height": 0.2,
            }],
        }],
    )

    conn = connect(settings.database_path)
    try:
        body = dataset_validation_service.validate_dataset(conn, settings, dataset["id"])
    finally:
        conn.close()

    assert body["status"] == "NOT_READY"
    assert body["ready_for_export"] is False
    assert any(e["code"] == "invalid_bbox" and e["image_id"] == img["id"] for e in body["errors"])


def test_invalid_category_reference_fails_validation(client, dataset, make_image, settings, monkeypatch):
    img = _upload(client, dataset, make_image, sample_id="S-1")
    cats = _defect_categories(client, dataset["product_id"])
    ok_cat = _ok_category(client, dataset["product_id"])
    _annotate_ng(client, img["id"], cats[0]["id"])

    monkeypatch.setattr(
        annotation_repo,
        "get_for_dataset",
        lambda conn, ds_id: [{
            "id": 1,
            "image_id": img["id"],
            "result": "NG",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "annotations": [
                {"id": 1, "category_id": 99999, "category_name": None, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2},
                {"id": 2, "category_id": ok_cat["id"], "category_name": ok_cat["name"], "x": 0.3, "y": 0.3, "width": 0.2, "height": 0.2},
            ],
        }],
    )

    conn = connect(settings.database_path)
    try:
        body = dataset_validation_service.validate_dataset(conn, settings, dataset["id"])
    finally:
        conn.close()

    assert body["status"] == "NOT_READY"
    assert body["ready_for_export"] is False
    assert any(e["code"] == "invalid_category" and e["image_id"] == img["id"] for e in body["errors"])
    assert any(e["code"] == "ok_category_in_box" and e["image_id"] == img["id"] for e in body["errors"])


def test_duplicate_images_and_sample_grouping_prevent_leakage(client, dataset, make_image):
    # 5 copies of the same physical sample + same bytes -> must all land in 1 split (train),
    # leaving val and test empty despite 5 total images.
    for idx in range(5):
        img = _upload(client, dataset, make_image, color=(99, 99, 99), sample_id="SAME-PART", name=f"dup_{idx}.png")
        _annotate_ok(client, img["id"])

    body = client.post(f"/api/datasets/{dataset['id']}/validate").json()
    assert body["status"] == "READY"
    assert body["splits"] == {"train": 5, "val": 0, "test": 0}
    assert any(w["code"] == "insufficient_groups" for w in body["warnings"])
    empty_warnings = [w for w in body["warnings"] if w["code"] == "empty_split"]
    assert len(empty_warnings) == 2


def test_insufficient_groups_and_empty_val_test_splits_warn(client, dataset, make_image):
    for idx in range(2):
        img = _upload(client, dataset, make_image, color=(idx * 40, 10, 10), sample_id=f"G-{idx}")
        _annotate_ok(client, img["id"])

    body = client.post(f"/api/datasets/{dataset['id']}/validate").json()
    assert body["status"] == "READY"
    assert body["splits"] == {"train": 1, "val": 1, "test": 0}
    assert any(w["code"] == "insufficient_groups" for w in body["warnings"])
    empty_warnings = [w for w in body["warnings"] if w["code"] == "empty_split"]
    assert len(empty_warnings) == 1
    assert "'test'" in empty_warnings[0]["message"]


def test_get_validation_recomputes_and_404s_for_missing_dataset(client, dataset, make_image):
    img = _upload(client, dataset, make_image, sample_id="S-1")
    _annotate_ok(client, img["id"])

    res = client.get(f"/api/datasets/{dataset['id']}/validation")
    assert res.status_code == 200
    assert res.json()["dataset_id"] == dataset["id"]
    assert client.get("/api/datasets/99999/validation").status_code == 404
