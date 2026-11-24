from tests.conftest import png_part


def test_create_dataset_creates_folders(client, oil_filter, settings):
    response = client.post("/api/datasets", json={"product_id": oil_filter["id"], "name": "Night shift"})
    assert response.status_code == 201
    body = response.json()
    assert body["product_name"] == "Automotive Oil Filter" and body["image_count"] == 0
    folder = f"p{oil_filter['id']}/d{body['id']}"
    assert (settings.raw_dir / folder).is_dir()
    assert (settings.annotated_dir / folder).is_dir()
    assert (settings.processed_dir / folder).is_dir()


def test_dataset_creation_errors(client, oil_filter, dataset):
    dup = client.post("/api/datasets", json={"product_id": oil_filter["id"], "name": "batch 1"})
    assert dup.status_code == 409
    assert client.post("/api/datasets", json={"product_id": 9999, "name": "x"}).status_code == 404
    assert client.post("/api/datasets", json={"product_id": 1, "name": ""}).status_code == 422


def test_list_get_update_datasets(client, oil_filter, dataset):
    listed = client.get("/api/datasets", params={"product_id": oil_filter["id"]}).json()
    assert [d["id"] for d in listed] == [dataset["id"]]
    assert client.get(f"/api/datasets/{dataset['id']}").status_code == 200
    renamed = client.patch(f"/api/datasets/{dataset['id']}", json={"name": "Renamed"})
    assert renamed.json()["name"] == "Renamed"
    assert client.get("/api/datasets/9999").status_code == 404


def test_delete_empty_dataset(client, dataset):
    assert client.delete(f"/api/datasets/{dataset['id']}").status_code == 200
    assert client.get(f"/api/datasets/{dataset['id']}").status_code == 404


def test_deleting_dataset_with_images_requires_force(client, dataset, make_image, settings):
    uploaded = client.post(f"/api/datasets/{dataset['id']}/images", files={"file": png_part(make_image())}).json()
    refused = client.delete(f"/api/datasets/{dataset['id']}")
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "dataset_not_empty"
    assert client.get(f"/api/images/{uploaded['id']}").status_code == 200
    forced = client.delete(f"/api/datasets/{dataset['id']}", params={"force": "true"})
    assert forced.status_code == 200 and forced.json()["deleted_images"] == 1
    assert client.get(f"/api/images/{uploaded['id']}").status_code == 404
    assert not list(settings.raw_dir.rglob(uploaded["stored_filename"]))
