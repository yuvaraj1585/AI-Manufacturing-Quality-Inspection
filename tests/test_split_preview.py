from tests.conftest import png_part


def test_images_of_one_sample_never_span_splits(client, dataset, make_image):
    url = f"/api/datasets/{dataset['id']}/images"
    ids_by_sample = {}
    shade = 0
    for sample in ("S1", "S2", "S3", "S4", "S5"):
        files = []
        for _ in range(4):
            shade += 1
            files.append(("files", (f"{sample}_{shade}.png", make_image(color=(shade, 0, 0)), "image/png")))
        body = client.post(f"{url}/batch", files=files, data={"sample_id": sample}).json()
        ids_by_sample[sample] = {i["id"] for i in body["accepted"]}

    plan = client.get(f"/api/datasets/{dataset['id']}/split-preview").json()
    assert plan["total_images"] == 20 and plan["total_groups"] == 5
    assert plan["groups_spanning_multiple_splits"] == 0
    for ids in ids_by_sample.values():
        homes = {name for name, bucket in plan["splits"].items() if ids & set(bucket["image_ids"])}
        assert len(homes) == 1
    assert sum(b["images"] for b in plan["splits"].values()) == 20
    assert plan == client.get(f"/api/datasets/{dataset['id']}/split-preview").json()  # deterministic


def test_identical_images_are_kept_together_even_without_sample_id(client, dataset, make_image):
    url = f"/api/datasets/{dataset['id']}/images"
    same = make_image(color=(7, 7, 7))
    a = client.post(url, files={"file": png_part(same)}).json()
    b = client.post(url, files={"file": png_part(same)}).json()
    for n in range(8):
        client.post(url, files={"file": png_part(make_image(color=(n * 20, 1, 1)))})
    plan = client.get(f"/api/datasets/{dataset['id']}/split-preview").json()
    homes = {name for name, bucket in plan["splits"].items() if {a["id"], b["id"]} & set(bucket["image_ids"])}
    assert len(homes) == 1


def test_split_ratios_must_sum_to_one(client, dataset):
    response = client.get(f"/api/datasets/{dataset['id']}/split-preview", params={"train": 0.5, "val": 0.2, "test": 0.1})
    assert response.status_code == 422
