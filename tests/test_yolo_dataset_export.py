from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

from backend.database.connection import connect
from backend.services import split_service
from tests.conftest import png_part


def _upload(client, dataset, make_image, *, color=(200, 30, 30), sample_id=None, name="part.png"):
    data = {"sample_id": sample_id} if sample_id is not None else {}
    res = client.post(
        f"/api/datasets/{dataset['id']}/images",
        files={"file": png_part(make_image(color=color), name=name)},
        data=data,
    )
    assert res.status_code == 201, res.text
    return res.json()


def _defect_categories(client, product_id):
    return [c for c in client.get(f"/api/products/{product_id}/categories").json() if not c["is_ok"]]


def _annotate_ok(client, image_id):
    res = client.put(f"/api/images/{image_id}/annotations", json={"result": "OK", "annotations": []})
    assert res.status_code == 200, res.text


def _annotate_ng(client, image_id, category_id, box=None):
    box = box or {"category_id": category_id, "x": 0.2, "y": 0.3, "width": 0.4, "height": 0.2}
    res = client.put(f"/api/images/{image_id}/annotations", json={"result": "NG", "annotations": [box]})
    assert res.status_code == 200, res.text


def _download_zip(client, export_body) -> zipfile.ZipFile:
    dl = client.get(export_body["download_url"])
    assert dl.status_code == 200, dl.text
    assert dl.headers["content-type"] == "application/zip"
    assert len(dl.content) == export_body["zip_size_bytes"]
    return zipfile.ZipFile(io.BytesIO(dl.content))


def test_export_yolo_dataset_structure_splits_labels_and_data_yaml(client, dataset, make_image):
    cats = _defect_categories(client, dataset["product_id"])
    ok_ids = set()
    ng_ids = set()
    uploaded = []

    for idx in range(10):
        img = _upload(client, dataset, make_image, color=(10 + idx * 15, 30, 40), sample_id=f"SAMPLE-{idx}", name="part.png")
        uploaded.append(img)
        if idx < 4:
            _annotate_ok(client, img["id"])
            ok_ids.add(img["stored_filename"])
        else:
            _annotate_ng(client, img["id"], cats[idx % 2]["id"])
            ng_ids.add(img["stored_filename"])

    res = client.post(f"/api/datasets/{dataset['id']}/export")
    assert res.status_code == 200, res.text
    body = res.json()

    assert body["dataset_id"] == dataset["id"]
    assert body["total_images"] == 10
    assert body["splits"] == {"train": 7, "val": 2, "test": 1}
    assert body["num_classes"] == len(cats)
    assert body["zip_filename"].endswith(".zip")
    assert body["zip_size_bytes"] > 0

    with _download_zip(client, body) as zf:
        names = set(zf.namelist())
        assert "yolo_dataset/data.yaml" in names

        data_yaml = zf.read("yolo_dataset/data.yaml").decode("utf-8")
        assert "path: ." in data_yaml
        assert "train: images/train" in data_yaml
        assert "val: images/val" in data_yaml
        assert "test: images/test" in data_yaml
        assert f"nc: {len(cats)}" in data_yaml
        assert "OK (Good)" not in data_yaml
        for idx, cat in enumerate(cats):
            assert f"  {idx}: {cat['name']}" in data_yaml

        # Verify no unrelated DB, config, or secret files exist in ZIP.
        for name in names:
            assert name.startswith("yolo_dataset/")
            assert not name.endswith(".db")
            assert ".env" not in name

        # Verify all expected split directories are present in the ZIP.
        for split_name in split_service.SPLITS:
            assert f"yolo_dataset/images/{split_name}/" in names
            assert f"yolo_dataset/labels/{split_name}/" in names

        # Verify split file counts and matching image/label pairs (excluding directory entries).
        for split_name, expected_count in [("train", 7), ("val", 2), ("test", 1)]:
            split_images = [
                n for n in names
                if n.startswith(f"yolo_dataset/images/{split_name}/") and not n.endswith("/")
            ]
            split_labels = [
                n for n in names
                if n.startswith(f"yolo_dataset/labels/{split_name}/") and not n.endswith("/")
            ]
            assert len(split_images) == expected_count
            assert len(split_labels) == expected_count

            image_stems = {Path(n).stem for n in split_images}
            label_stems = {Path(n).stem for n in split_labels}
            assert image_stems == label_stems

        # Verify OK images have empty labels and NG images have 6-decimal YOLO lines.
        for img in uploaded:
            stem = Path(img["stored_filename"]).stem
            label_entries = [n for n in names if n.endswith(f"/{stem}.txt")]
            assert len(label_entries) == 1
            content = zf.read(label_entries[0]).decode("utf-8")
            if img["stored_filename"] in ok_ids:
                assert content == ""
            else:
                lines = content.splitlines()
                assert len(lines) == 1
                parts = lines[0].split()
                assert len(parts) == 5
                assert parts[1:] == ["0.400000", "0.400000", "0.400000", "0.200000"]


def test_export_preserves_leakage_safe_sample_and_sha256_grouping(client, dataset, make_image):
    # Group A: 3 different images sharing sample_id "PART-A"
    group_a_stems = []
    for idx in range(3):
        img = _upload(client, dataset, make_image, color=(10 + idx * 10, 80, 90), sample_id="PART-A", name=f"a_{idx}.png")
        _annotate_ok(client, img["id"])
        group_a_stems.append(Path(img["stored_filename"]).stem)

    # Group B: 3 byte-identical images without sample_id (grouped by SHA256)
    group_b_stems = []
    for idx in range(3):
        img = _upload(client, dataset, make_image, color=(220, 220, 220), name=f"b_{idx}.png")
        _annotate_ok(client, img["id"])
        group_b_stems.append(Path(img["stored_filename"]).stem)

    # Group C..F: 4 more independent images
    for idx in range(4):
        img = _upload(client, dataset, make_image, color=(50, 100 + idx * 20, 150), sample_id=f"PART-{idx}", name=f"c_{idx}.png")
        _annotate_ok(client, img["id"])

    body = client.post(f"/api/datasets/{dataset['id']}/export").json()
    with _download_zip(client, body) as zf:
        names = zf.namelist()

        def split_of(stem: str) -> str:
            for s in split_service.SPLITS:
                if f"yolo_dataset/labels/{s}/{stem}.txt" in names:
                    return s
            raise AssertionError(f"Missing {stem}")

        assert len({split_of(s) for s in group_a_stems}) == 1
        assert len({split_of(s) for s in group_b_stems}) == 1


def test_export_rejects_unlabelled_needs_review_and_invalid_datasets(client, dataset, make_image):
    # Empty dataset rejected
    empty_res = client.post(f"/api/datasets/{dataset['id']}/export")
    assert empty_res.status_code == 422
    assert empty_res.json()["error"]["code"] == "dataset_not_ready"

    # Unlabelled image rejected
    img1 = _upload(client, dataset, make_image, color=(10, 10, 10), sample_id="S-1")
    unlabelled_res = client.post(f"/api/datasets/{dataset['id']}/export")
    assert unlabelled_res.status_code == 422

    # Labelled OK + needs_review image rejected
    _annotate_ok(client, img1["id"])
    img2 = _upload(client, dataset, make_image, color=(20, 20, 20), sample_id="S-2")
    client.patch(f"/api/images/{img2['id']}", json={"label_status": "needs_review"})
    review_res = client.post(f"/api/datasets/{dataset['id']}/export")
    assert review_res.status_code == 422
    assert any(e["code"] == "needs_review_image" for e in review_res.json()["error"]["details"]["errors"])


def test_download_rejects_invalid_export_ids_and_path_traversal(client, dataset, make_image):
    img = _upload(client, dataset, make_image, sample_id="S-1")
    _annotate_ok(client, img["id"])
    assert client.post(f"/api/datasets/{dataset['id']}/export").status_code == 200

    assert client.get(f"/api/datasets/{dataset['id']}/exports/00000000000000000000000000000000/download").status_code == 404
    assert client.get(f"/api/datasets/{dataset['id']}/exports/not-a-valid-hex/download").status_code == 422
    assert client.get(f"/api/datasets/{dataset['id']}/exports/..%2F..%2Fsecret/download").status_code in (404, 422)


def test_temporary_export_directories_are_cleaned_up(client, dataset, make_image, settings):
    img = _upload(client, dataset, make_image, sample_id="S-1")
    _annotate_ok(client, img["id"])

    temp_root = Path(tempfile.gettempdir())
    before = {p.name for p in temp_root.glob(f"yolo_export_{dataset['id']}_*")}
    res = client.post(f"/api/datasets/{dataset['id']}/export")
    assert res.status_code == 200
    after = {p.name for p in temp_root.glob(f"yolo_export_{dataset['id']}_*")}
    assert after == before

    # Two exports do not overwrite each other.
    res2 = client.post(f"/api/datasets/{dataset['id']}/export")
    assert res2.status_code == 200
    assert res.json()["export_id"] != res2.json()["export_id"]
    assert client.get(res.json()["download_url"]).status_code == 200
    assert client.get(res2.json()["download_url"]).status_code == 200


def test_single_image_export_preserves_empty_split_directories(client, dataset, make_image, tmp_path):
    cats = _defect_categories(client, dataset["product_id"])
    img = _upload(client, dataset, make_image, sample_id="SINGLE-1")
    _annotate_ng(client, img["id"], cats[0]["id"])

    val_res = client.post(f"/api/datasets/{dataset['id']}/validate").json()
    assert val_res["ready_for_export"] is True
    assert val_res["splits"] == {"train": 1, "val": 0, "test": 0}
    assert len([w for w in val_res["warnings"] if w["code"] == "empty_split"]) == 2

    exp_res = client.post(f"/api/datasets/{dataset['id']}/export")
    assert exp_res.status_code == 200, exp_res.text
    body = exp_res.json()
    assert body["splits"] == {"train": 1, "val": 0, "test": 0}

    with _download_zip(client, body) as zf:
        zf.extractall(tmp_path)

    root = tmp_path / "yolo_dataset"
    for split in split_service.SPLITS:
        assert (root / "images" / split).is_dir()
        assert (root / "labels" / split).is_dir()
    assert len(list((root / "images" / "train").iterdir())) == 1
    assert len(list((root / "images" / "val").iterdir())) == 0
    assert len(list((root / "images" / "test").iterdir())) == 0
    assert len(list((root / "labels" / "val").iterdir())) == 0
    assert len(list((root / "labels" / "test").iterdir())) == 0


def test_training_readiness_distinction_requires_non_empty_splits():
    from scripts.verify_yolo_export import assess_training_readiness

    ready, reasons = assess_training_readiness({"train": 4, "val": 1, "test": 1})
    assert ready is True
    assert reasons == []

    not_ready, reasons = assess_training_readiness({"train": 1, "val": 0, "test": 0})
    assert not_ready is False
    assert len(reasons) == 2
