import io

from tests.conftest import png_part


def upload_url(dataset):
    return f"/api/datasets/{dataset['id']}/images"


def test_single_image_upload(client, dataset, make_image, settings):
    response = client.post(upload_url(dataset), files={"file": png_part(make_image(size=(80, 60)))})
    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["width"], body["height"], body["format"]) == (80, 60, "PNG")
    assert body["label_status"] == "unlabelled" and body["file_size"] > 0
    assert body["original_filename"] == "part.png" and body["stored_filename"] != "part.png"
    assert body["product_id"] == dataset["product_id"]
    stored = list(settings.raw_dir.rglob(body["stored_filename"]))
    assert len(stored) == 1 and stored[0].stat().st_size == body["file_size"]


def test_multiple_image_upload(client, dataset, make_image):
    files = [
        ("files", ("a.png", make_image("PNG", color=(1, 1, 1)), "image/png")),
        ("files", ("b.jpg", make_image("JPEG"), "image/jpeg")),
        ("files", ("c.jpeg", make_image("JPEG", color=(5, 5, 5)), "image/jpeg")),
        ("files", ("d.webp", make_image("WEBP"), "image/webp")),
    ]
    response = client.post(f"{upload_url(dataset)}/batch", files=files, data={"sample_id": "SN-1"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["accepted_count"] == 4 and body["rejected_count"] == 0
    assert {i["format"] for i in body["accepted"]} == {"PNG", "JPEG", "WEBP"}
    assert all(i["sample_id"] == "SN-1" for i in body["accepted"])


def test_batch_with_some_invalid_files_saves_the_valid_ones(client, dataset, make_image):
    files = [("files", png_part(make_image())), ("files", ("notes.txt", b"hello", "text/plain"))]
    response = client.post(f"{upload_url(dataset)}/batch", files=files)
    assert response.status_code == 201
    body = response.json()
    assert body["accepted_count"] == 1 and body["rejected_count"] == 1
    assert body["rejected"][0]["filename"] == "notes.txt" and body["rejected"][0]["code"] == "unsupported_file_type"


def test_batch_where_every_file_is_invalid_returns_422(client, dataset):
    response = client.post(f"{upload_url(dataset)}/batch", files=[("files", ("x.txt", b"no", "text/plain"))])
    assert response.status_code == 422
    assert response.json()["error"]["details"]["rejected_count"] == 1


def test_batch_file_count_limit(client, dataset, make_image):
    files = [("files", (f"{i}.png", make_image(color=(i, i, i)), "image/png")) for i in range(6)]
    response = client.post(f"{upload_url(dataset)}/batch", files=files)
    assert response.status_code == 422 and response.json()["error"]["code"] == "too_many_files"


def test_invalid_file_content_is_rejected(client, dataset, settings):
    response = client.post(upload_url(dataset), files={"file": ("broken.png", b"this is not an image", "image/png")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"
    assert not any(p.is_file() for p in settings.raw_dir.rglob("*") if p.name != ".gitkeep")


def test_truncated_image_is_rejected(client, dataset, make_image):
    data = make_image(size=(300, 300))[:-200]
    response = client.post(upload_url(dataset), files={"file": png_part(data)})
    assert response.status_code == 400


def test_empty_file_is_rejected(client, dataset):
    assert client.post(upload_url(dataset), files={"file": png_part(b"")}).status_code == 400


def test_unsupported_file_format_is_rejected(client, dataset, make_image):
    gif = client.post(upload_url(dataset), files={"file": ("anim.gif", make_image("GIF"), "image/gif")})
    assert gif.status_code == 415 and gif.json()["error"]["code"] == "unsupported_file_type"
    text = client.post(upload_url(dataset), files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")})
    assert text.status_code == 415
    disguised = client.post(upload_url(dataset), files={"file": ("fake.png", make_image("GIF"), "image/png")})
    assert disguised.status_code == 415


def test_oversized_file_is_rejected(client, dataset):
    import os
    from PIL import Image

    noisy = io.BytesIO()
    Image.frombytes("RGB", (200, 200), os.urandom(200 * 200 * 3)).save(noisy, "PNG")
    assert len(noisy.getvalue()) > 50 * 1024  # limit is 0.05 MB in tests
    response = client.post(upload_url(dataset), files={"file": png_part(noisy.getvalue(), "big.png")})
    assert response.status_code == 413 and response.json()["error"]["code"] == "file_too_large"


def test_upload_to_missing_dataset(client, make_image):
    assert client.post("/api/datasets/9999/images", files={"file": png_part(make_image())}).status_code == 404


def test_duplicate_filenames_never_overwrite(client, dataset, make_image, raw_path):
    first = client.post(upload_url(dataset), files={"file": png_part(make_image(color=(1, 2, 3)))}).json()
    second = client.post(upload_url(dataset), files={"file": png_part(make_image(color=(9, 8, 7)))}).json()
    assert first["original_filename"] == second["original_filename"] == "part.png"
    assert first["stored_filename"] != second["stored_filename"]
    first_path, second_path = raw_path(first["id"]), raw_path(second["id"])
    assert first_path != second_path
    assert first_path.read_bytes() != second_path.read_bytes()  # the first upload was not overwritten


def test_identical_content_is_flagged_but_stored(client, dataset, make_image):
    data = make_image()
    first = client.post(upload_url(dataset), files={"file": png_part(data)}).json()
    second = client.post(upload_url(dataset), files={"file": png_part(data)}).json()
    assert second["duplicate_of"] == first["id"] and second["id"] != first["id"]


def test_path_in_filename_is_neutralised(client, dataset, make_image, settings, raw_path):
    body = client.post(upload_url(dataset), files={"file": ("../../evil.png", make_image(), "image/png")}).json()
    assert body["original_filename"] == "evil.png"
    assert raw_path(body["id"]).resolve().is_relative_to(settings.raw_dir.resolve())


def test_image_deletion_removes_record_and_file(client, dataset, make_image, raw_path):
    image = client.post(upload_url(dataset), files={"file": png_part(make_image())}).json()
    path = raw_path(image["id"])
    assert path.is_file()
    response = client.delete(f"/api/images/{image['id']}")
    assert response.status_code == 200 and response.json()["deleted"] is True
    assert not path.exists()
    assert client.get(f"/api/images/{image['id']}").status_code == 404
    assert client.delete(f"/api/images/{image['id']}").status_code == 404


def test_deleting_image_whose_file_is_already_gone(client, dataset, make_image, raw_path):
    image = client.post(upload_url(dataset), files={"file": png_part(make_image())}).json()
    raw_path(image["id"]).unlink()
    response = client.delete(f"/api/images/{image['id']}")
    assert response.status_code == 200 and response.json()["file_was_missing"] is True


def test_consistency_check(client, dataset, make_image, raw_path):
    image = client.post(upload_url(dataset), files={"file": png_part(make_image())}).json()
    url = f"/api/datasets/{dataset['id']}/consistency"
    assert client.get(url).json()["consistent"] is True
    raw_path(image["id"]).unlink()
    report = client.get(url).json()
    assert report["consistent"] is False and report["missing_files"][0]["image_id"] == image["id"]


def test_list_search_filter_and_preview(client, oil_filter, dataset, make_image):
    client.post(upload_url(dataset), files={"file": ("scratch_01.png", make_image("PNG"), "image/png")})
    client.post(upload_url(dataset), files={"file": ("dent_02.jpg", make_image("JPEG"), "image/jpeg")}, data={"sample_id": "A7"})
    other = client.post("/api/datasets", json={"product_id": oil_filter["id"], "name": "Other"}).json()
    client.post(upload_url(other), files={"file": png_part(make_image(color=(3, 3, 3)))})

    assert client.get("/api/images").json()["total"] == 3
    assert client.get("/api/images", params={"dataset_id": dataset["id"]}).json()["total"] == 2
    assert client.get("/api/images", params={"product_id": oil_filter["id"]}).json()["total"] == 3
    assert client.get("/api/images", params={"search": "dent"}).json()["total"] == 1
    assert client.get("/api/images", params={"search": "A7"}).json()["total"] == 1
    assert client.get("/api/images", params={"format": "JPEG"}).json()["total"] == 1
    assert client.get("/api/images", params={"label_status": "labelled"}).json()["total"] == 0
    assert client.get("/api/images", params={"limit": 2}).json()["items"].__len__() == 2
    assert client.get("/api/images", params={"format": "GIF"}).status_code == 422

    item = client.get("/api/images", params={"search": "scratch"}).json()["items"][0]
    original = client.get(item["file_url"])
    assert original.status_code == 200 and original.headers["content-type"] == "image/png"
    thumb = client.get(item["thumbnail_url"], params={"size": 32})
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"


def test_update_label_status(client, dataset, make_image):
    image = client.post(upload_url(dataset), files={"file": png_part(make_image())}).json()
    updated = client.patch(f"/api/images/{image['id']}", json={"label_status": "needs_review"})
    assert updated.status_code == 200 and updated.json()["label_status"] == "needs_review"
    assert client.patch(f"/api/images/{image['id']}", json={"label_status": "bogus"}).status_code == 422


def test_internal_paths_are_never_exposed_by_the_api(client, dataset, make_image):
    image = client.post(upload_url(dataset), files={"file": png_part(make_image())}).json()
    batch = client.post(f"{upload_url(dataset)}/batch", files=[("files", png_part(make_image(color=(5, 5, 5))))]).json()
    listed = client.get("/api/images").json()["items"]
    for item in [image, client.get(f"/api/images/{image['id']}").json(), batch["accepted"][0], *listed]:
        assert "relative_path" not in item
        assert "\\" not in item["stored_filename"] and "/" not in item["stored_filename"]
