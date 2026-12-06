def test_create_and_list_products(client):
    assert client.get("/api/products").json() == []
    created = client.post("/api/products", json={"name": "Brake Pad", "description": "Friction pads"})
    assert created.status_code == 201
    body = created.json()
    assert body["slug"] == "brake-pad" and body["dataset_count"] == 0 and body["image_count"] == 0
    assert client.post("/api/products", json={"name": "Tyre", "description": "Rubber tyre"}).status_code == 201
    names = [p["name"] for p in client.get("/api/products").json()]
    assert names == ["Brake Pad", "Tyre"]


def test_new_product_gets_ok_category(client):
    pid = client.post("/api/products", json={"name": "Gasket"}).json()["id"]
    categories = client.get(f"/api/products/{pid}/categories").json()
    assert [c["name"] for c in categories] == ["OK (Good)"]


def test_duplicate_product_name_is_rejected_case_insensitively(client):
    assert client.post("/api/products", json={"name": "Piston"}).status_code == 201
    response = client.post("/api/products", json={"name": "piston"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_product_input_validation(client):
    assert client.post("/api/products", json={"name": "   "}).status_code == 422
    assert client.post("/api/products", json={}).status_code == 422
    assert client.post("/api/products", json={"name": "x", "unknown": 1}).status_code == 422
    assert client.post("/api/products", json={"name": "x" * 101}).status_code == 422


def test_get_update_product(client, oil_filter):
    pid = oil_filter["id"]
    assert client.get(f"/api/products/{pid}").json()["name"] == oil_filter["name"]
    updated = client.patch(f"/api/products/{pid}", json={"description": "New text"})
    assert updated.status_code == 200 and updated.json()["description"] == "New text"
    assert client.patch(f"/api/products/{pid}", json={}).status_code == 422
    assert client.get("/api/products/9999").status_code == 404


def test_cannot_delete_product_that_has_datasets(client, oil_filter, dataset):
    response = client.delete(f"/api/products/{oil_filter['id']}")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "product_in_use"
    assert client.get(f"/api/products/{oil_filter['id']}").status_code == 200  # still there


def test_delete_empty_product(client):
    pid = client.post("/api/products", json={"name": "Temp"}).json()["id"]
    assert client.delete(f"/api/products/{pid}").status_code == 204
    assert client.get(f"/api/products/{pid}").status_code == 404
