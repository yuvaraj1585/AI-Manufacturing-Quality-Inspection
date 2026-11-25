from __future__ import annotations

from tests.conftest import png_part


def _upload(client, dataset, make_image):
    response = client.post(
        f"/api/datasets/{dataset['id']}/images",
        files={"file": png_part(make_image())},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _defect_category(client, product_id):
    categories = client.get(f"/api/products/{product_id}/categories").json()
    return next(category for category in categories if not category["is_ok"])


def test_annotations_start_empty_and_save_ng_boxes(client, dataset, make_image):
    image = _upload(client, dataset, make_image)
    url = f"/api/images/{image['id']}/annotations"
    empty = client.get(url)
    assert empty.status_code == 200
    assert empty.json() == {"image_id": image["id"], "result": None, "annotations": [], "updated_at": None}

    category = _defect_category(client, image["product_id"])
    saved = client.put(url, json={
        "result": "NG",
        "annotations": [{"category_id": category["id"], "x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}],
    })
    assert saved.status_code == 200, saved.text
    body = saved.json()
    assert body["result"] == "NG"
    assert len(body["annotations"]) == 1
    assert body["annotations"][0]["category_name"] == category["name"]
    assert client.get(f"/api/images/{image['id']}").json()["label_status"] == "labelled"


def test_annotation_save_replaces_previous_boxes(client, dataset, make_image):
    image = _upload(client, dataset, make_image)
    category = _defect_category(client, image["product_id"])
    url = f"/api/images/{image['id']}/annotations"
    payload = {"result": "NG", "annotations": [
        {"category_id": category["id"], "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2},
    ]}
    assert client.put(url, json=payload).status_code == 200
    payload["annotations"] = [
        {"category_id": category["id"], "x": 0.4, "y": 0.3, "width": 0.2, "height": 0.2},
        {"category_id": category["id"], "x": 0.7, "y": 0.6, "width": 0.1, "height": 0.1},
    ]
    response = client.put(url, json=payload)
    assert response.status_code == 200
    assert len(response.json()["annotations"]) == 2
    assert response.json()["annotations"][0]["x"] == 0.4


def test_ok_image_has_no_boxes(client, dataset, make_image):
    image = _upload(client, dataset, make_image)
    response = client.put(f"/api/images/{image['id']}/annotations", json={"result": "OK", "annotations": []})
    assert response.status_code == 200, response.text
    assert response.json()["result"] == "OK"
    assert response.json()["annotations"] == []


def test_invalid_annotation_payloads_are_rejected(client, dataset, make_image):
    image = _upload(client, dataset, make_image)
    category = _defect_category(client, image["product_id"])
    url = f"/api/images/{image['id']}/annotations"
    ng_without_box = client.put(url, json={"result": "NG", "annotations": []})
    assert ng_without_box.status_code == 422
    ok_with_box = client.put(url, json={"result": "OK", "annotations": [
        {"category_id": category["id"], "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2},
    ]})
    assert ok_with_box.status_code == 422
    outside = client.put(url, json={"result": "NG", "annotations": [
        {"category_id": category["id"], "x": 0.9, "y": 0.1, "width": 0.2, "height": 0.2},
    ]})
    assert outside.status_code == 422


def test_annotation_category_must_belong_to_image_product(client, dataset, make_image, oil_filter):
    image = _upload(client, dataset, make_image)
    other_product = client.post("/api/products", json={"name": "Second product"}).json()
    other_category = client.post(
        f"/api/products/{other_product['id']}/categories",
        json={"name": "Other defect", "description": "", "is_ok": False},
    ).json()
    response = client.put(f"/api/images/{image['id']}/annotations", json={
        "result": "NG", "annotations": [{
            "category_id": other_category["id"], "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2,
        }],
    })
    assert response.status_code == 422


def test_annotations_disappear_when_image_is_deleted(client, dataset, make_image):
    image = _upload(client, dataset, make_image)
    category = _defect_category(client, image["product_id"])
    url = f"/api/images/{image['id']}/annotations"
    assert client.put(url, json={"result": "NG", "annotations": [{
        "category_id": category["id"], "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2,
    }]}).status_code == 200
    assert client.delete(f"/api/images/{image['id']}").status_code == 200
    assert client.get(url).status_code == 404
