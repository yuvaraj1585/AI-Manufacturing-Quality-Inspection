from tests.conftest import png_part


def test_stats_on_empty_database(client):
    body = client.get("/api/stats").json()
    assert body["products"] == 0
    assert body["total_images"] == 0
    assert body["label_status_distribution"] == {"unlabelled": 0, "labelled": 0, "needs_review": 0}
    assert body["dimensions"]["min_width"] is None
    assert body["images_per_product"] == []

    created = client.post("/api/products", json={"name": "Empty Product"}).json()
    after = client.get("/api/stats").json()
    assert after["products"] == 1
    assert after["images_per_product"] == [
        {"product_id": created["id"], "product_name": "Empty Product", "image_count": 0}
    ]


def test_dataset_statistics(client, oil_filter, dataset, make_image):
    url = f"/api/datasets/{dataset['id']}/images"
    first = client.post(url, files={"file": png_part(make_image("PNG", (64, 48)))}).json()
    client.post(url, files={"file": ("b.jpg", make_image("JPEG", (100, 80)), "image/jpeg")})
    client.post(url, files={"file": ("c.webp", make_image("WEBP", (64, 48), (9, 9, 9)), "image/webp")})
    client.patch(f"/api/images/{first['id']}", json={"label_status": "labelled"})

    stats = client.get("/api/stats").json()
    assert stats["total_images"] == 3 and stats["total_size_bytes"] > 0
    assert stats["format_distribution"] == {"PNG": 1, "JPEG": 1, "WEBP": 1}
    assert stats["label_status_distribution"] == {"unlabelled": 2, "labelled": 1, "needs_review": 0}
    assert stats["images_per_product"][0] == {"product_id": oil_filter["id"], "product_name": oil_filter["name"], "image_count": 3}
    assert stats["images_per_dataset"][0]["image_count"] == 3
    assert stats["dimensions"]["min_width"] == 64 and stats["dimensions"]["max_width"] == 100
    assert stats["dimensions"]["common_resolutions"][0] == {"width": 64, "height": 48, "count": 2}

    scoped = client.get(f"/api/datasets/{dataset['id']}/stats").json()
    assert scoped["total_images"] == 3 and scoped["scope"]["dataset_id"] == dataset["id"]
    assert client.get(f"/api/products/{oil_filter['id']}/stats").json()["total_images"] == 3
    assert client.get("/api/datasets/9999/stats").status_code == 404
