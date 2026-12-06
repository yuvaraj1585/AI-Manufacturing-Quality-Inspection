from __future__ import annotations

import pytest

from backend.database.connection import connect
from backend.errors import ValidationFailed
from backend.services.yolo_export_service import (
    build_yolo_class_mapping,
    convert_bbox_to_yolo,
    generate_yolo_label_content,
    get_yolo_class_mapping,
    yolo_label_filename,
)
from tests.conftest import png_part


def test_basic_bbox_coordinate_conversion():
    mapping = {2: 0}
    class_id, cx, cy, w, h = convert_bbox_to_yolo(
        {"category_id": 2, "x": 0.20, "y": 0.30, "width": 0.40, "height": 0.20},
        mapping,
    )
    assert class_id == 0
    assert cx == pytest.approx(0.40)
    assert cy == pytest.approx(0.40)
    assert w == pytest.approx(0.40)
    assert h == pytest.approx(0.20)


def test_center_x_and_center_y_calculation_and_size_preservation():
    mapping = {10: 3}
    class_id, cx, cy, w, h = convert_bbox_to_yolo(
        {"category_id": 10, "x": 0.15, "y": 0.25, "width": 0.50, "height": 0.30},
        mapping,
    )
    assert class_id == 3
    assert cx == pytest.approx(0.40)
    assert cy == pytest.approx(0.40)
    assert w == pytest.approx(0.50)
    assert h == pytest.approx(0.30)


def test_multiple_bounding_boxes_and_six_decimal_formatting():
    mapping = {2: 0, 5: 2}
    content = generate_yolo_label_content(
        "NG",
        [
            {"category_id": 2, "x": 0.2, "y": 0.3, "width": 0.4, "height": 0.2},
            {"category_id": 5, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.3},
        ],
        mapping,
    )
    lines = content.splitlines()
    assert len(lines) == 2
    assert lines[0] == "0 0.400000 0.400000 0.400000 0.200000"
    assert lines[1] == "2 0.200000 0.250000 0.200000 0.300000"


def test_ok_image_generates_empty_label_content():
    assert generate_yolo_label_content("OK", [], {2: 0}) == ""


def test_category_mapping_excludes_ok_and_orders_deterministically(client, oil_filter, settings):
    conn = connect(settings.database_path)
    try:
        mapping, ordered = get_yolo_class_mapping(conn, oil_filter["id"])
    finally:
        conn.close()

    categories = client.get(f"/api/products/{oil_filter['id']}/categories").json()
    ok_cats = [c for c in categories if c["is_ok"]]
    defect_cats = sorted((c for c in categories if not c["is_ok"]), key=lambda c: (c["sort_order"], c["id"]))

    assert len(ok_cats) == 1
    assert ok_cats[0]["id"] not in mapping
    assert len(mapping) == len(defect_cats)
    assert [c["id"] for c in ordered] == [c["id"] for c in defect_cats]
    for expected_idx, cat in enumerate(defect_cats):
        assert mapping[cat["id"]] == expected_idx


def test_build_mapping_rejects_when_only_ok_categories_exist():
    with pytest.raises(ValidationFailed):
        build_yolo_class_mapping([{"id": 1, "name": "OK (Good)", "is_ok": True, "sort_order": 0}])


def test_invalid_category_id_is_rejected():
    mapping = {2: 0}
    with pytest.raises(ValidationFailed):
        convert_bbox_to_yolo({"category_id": 999, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}, mapping)
    # OK category ID (e.g. 1) is excluded from mapping and therefore rejected.
    with pytest.raises(ValidationFailed):
        convert_bbox_to_yolo({"category_id": 1, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}, mapping)


@pytest.mark.parametrize(
    "box",
    [
        {"category_id": 2, "x": -0.01, "y": 0.1, "width": 0.2, "height": 0.2},
        {"category_id": 2, "x": 0.1, "y": -0.1, "width": 0.2, "height": 0.2},
        {"category_id": 2, "x": 1.05, "y": 0.1, "width": 0.1, "height": 0.1},
        {"category_id": 2, "x": 0.1, "y": 1.2, "width": 0.1, "height": 0.1},
        {"category_id": 2, "x": 0.1, "y": 0.1, "width": 0.0, "height": 0.2},
        {"category_id": 2, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.0},
        {"category_id": 2, "x": 0.1, "y": 0.1, "width": -0.2, "height": 0.2},
        {"category_id": 2, "x": 0.9, "y": 0.1, "width": 0.2, "height": 0.2},
        {"category_id": 2, "x": 0.1, "y": 0.85, "width": 0.2, "height": 0.2},
    ],
)
def test_invalid_bbox_coordinates_and_boundaries_are_rejected(box):
    with pytest.raises(ValidationFailed):
        convert_bbox_to_yolo(box, {2: 0})


def test_label_filenames_are_collision_safe(client, dataset, make_image):
    first = client.post(
        f"/api/datasets/{dataset['id']}/images",
        files={"file": png_part(make_image(color=(10, 20, 30)), name="same_name.png")},
    ).json()
    second = client.post(
        f"/api/datasets/{dataset['id']}/images",
        files={"file": png_part(make_image(color=(40, 50, 60)), name="same_name.png")},
    ).json()

    label1 = yolo_label_filename(first)
    label2 = yolo_label_filename(second)
    assert label1.endswith(".txt")
    assert label2.endswith(".txt")
    assert label1 != label2
