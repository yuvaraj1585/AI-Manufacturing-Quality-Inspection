"""Tests for trained model management and quality inspection APIs."""
from __future__ import annotations

from pathlib import Path

from tests.conftest import png_part


def _create_dummy_weights(tmp_path: Path, filename: str = "best.pt") -> Path:
    weights = tmp_path / filename
    weights.write_bytes(b"fake-yolo-weights-content")
    return weights


def test_model_registration_listing_and_activation(client, oil_filter, tmp_path):
    pid = oil_filter["id"]
    weights_v1 = _create_dummy_weights(tmp_path, "best_v1.pt")
    weights_v2 = _create_dummy_weights(tmp_path, "best_v2.pt")

    # Missing file is rejected
    missing = client.post(
        "/api/models",
        json={"product_id": pid, "name": "test-cls", "file_path": str(tmp_path / "missing.pt"), "version": "1"},
    )
    assert missing.status_code == 422
    assert missing.json()["error"]["code"] == "model_file_missing"

    # Register two inactive versions
    r1 = client.post(
        "/api/models",
        json={
            "product_id": pid,
            "name": "test-cls",
            "file_path": str(weights_v1),
            "version": "1",
            "metrics": {"metrics_accuracy_top1": 0.95},
        },
    )
    assert r1.status_code == 201, r1.text
    m1 = r1.json()
    assert m1["is_active"] is False
    assert m1["file_exists"] is True

    # Duplicate (product_id, name, version) rejected
    dup = client.post(
        "/api/models",
        json={"product_id": pid, "name": "test-cls", "file_path": str(weights_v1), "version": "1"},
    )
    assert dup.status_code == 409

    r2 = client.post(
        "/api/models",
        json={"product_id": pid, "name": "test-cls", "file_path": str(weights_v2), "version": "2"},
    )
    assert r2.status_code == 201
    m2 = r2.json()

    # No active model yet
    assert client.get(f"/api/models/active?product_id={pid}").status_code == 404

    # Wrong product ownership check fails
    other = client.post("/api/products", json={"name": "Other Part"}).json()
    assert client.get(f"/api/models/{m1['id']}?product_id={other['id']}").status_code == 404
    assert client.post(f"/api/models/{m1['id']}/activate?product_id={other['id']}").status_code == 404

    # Activate m1, then switch to m2 -> only m2 stays active
    act1 = client.post(f"/api/models/{m1['id']}/activate?product_id={pid}")
    assert act1.status_code == 200
    assert act1.json()["is_active"] is True

    act2 = client.post(f"/api/models/{m2['id']}/activate?product_id={pid}")
    assert act2.status_code == 200
    assert act2.json()["is_active"] is True

    active = client.get(f"/api/models/active?product_id={pid}").json()
    assert active["id"] == m2["id"]

    listed = client.get(f"/api/models?product_id={pid}").json()
    assert len(listed) == 2
    assert [m["id"] for m in listed if m["is_active"]] == [m2["id"]]


def test_inspection_requires_active_model_and_saves_results(client, oil_filter, make_image, tmp_path, monkeypatch):
    pid = oil_filter["id"]
    img_bytes = make_image("PNG")

    # Fails without an active model
    no_model = client.post(
        "/api/inspections",
        data={"product_id": str(pid)},
        files={"file": png_part(img_bytes)},
    )
    assert no_model.status_code == 404
    assert no_model.json()["error"]["code"] == "no_active_model"

    # Register & activate a model
    weights = _create_dummy_weights(tmp_path, "best.pt")
    model = client.post(
        "/api/models",
        json={"product_id": pid, "name": "part-cls", "file_path": str(weights), "version": "1"},
    ).json()
    assert client.post(f"/api/models/{model['id']}/activate").status_code == 200

    # Invalid file type rejected
    bad_file = client.post(
        "/api/inspections",
        data={"product_id": str(pid)},
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_file.status_code == 415

    # Mock YOLO inference for good -> OK
    monkeypatch.setattr(
        "backend.services.prediction_service.predict_on_file",
        lambda _w, _img: {
            "predicted_class": "good",
            "confidence": 0.975,
            "probabilities": {"good": 0.975, "defective": 0.025},
            "class_names": ["defective", "good"],
        },
    )
    ok_resp = client.post(
        "/api/inspections",
        data={"product_id": str(pid)},
        files={"file": png_part(img_bytes, "ok.png")},
    )
    assert ok_resp.status_code == 201, ok_resp.text
    ok_body = ok_resp.json()
    assert ok_body["result"] == "OK"
    assert ok_body["confidence"] == 0.975
    assert ok_body["predicted_class"] == "good"
    assert ok_body["defect_category_id"] is None

    # Mock YOLO inference for Scratch (matches oil_filter category) -> NG with defect_category_id
    monkeypatch.setattr(
        "backend.services.prediction_service.predict_on_file",
        lambda _w, _img: {
            "predicted_class": "Scratch",
            "confidence": 0.88,
            "probabilities": {"Scratch": 0.88, "good": 0.12},
            "class_names": ["Scratch", "good"],
        },
    )
    ng_resp = client.post(
        "/api/inspections",
        data={"product_id": str(pid)},
        files={"file": png_part(img_bytes, "scratch.png")},
    )
    assert ng_resp.status_code == 201, ng_resp.text
    ng_body = ng_resp.json()
    assert ng_body["result"] == "NG"
    assert ng_body["defect_category_name"] == "Scratch"
    assert ng_body["defect_category_id"] is not None

    # Saved image can be fetched inline
    img_resp = client.get(ok_body["image_url"])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"].startswith("image/png")

    # History endpoint lists and filters both records
    all_hist = client.get(f"/api/inspections?product_id={pid}").json()
    assert all_hist["total"] == 2
    assert all_hist["summary"] == {"total": 2, "ok_count": 1, "ng_count": 1}

    ng_hist = client.get(f"/api/inspections?product_id={pid}&result=NG").json()
    assert ng_hist["total"] == 1
    assert ng_hist["items"][0]["id"] == ng_body["id"]
