from __future__ import annotations

import sqlite3

from backend.database.connection import connect
from backend.database.schema import initialize_database
from tests.conftest import png_part


def test_fresh_db_has_no_seeded_products(client):
    assert client.get("/api/products").json() == []
    stats = client.get("/api/stats").json()
    assert stats["products"] == 0
    assert stats["defect_categories"] == 0
    assert stats["datasets"] == 0


def test_product_crud_with_sku_image_and_search(client):
    rim = client.post(
        "/api/products",
        json={
            "name": "Car Tyre Rim",
            "description": "Alloy rim inspection",
            "sku": "RIM-18-ALU",
            "image_url": "https://example.com/rim.png",
        },
    )
    assert rim.status_code == 201, rim.text
    rim_data = rim.json()
    assert rim_data["sku"] == "RIM-18-ALU"
    assert rim_data["image_url"] == "https://example.com/rim.png"
    assert rim_data["category_count"] == 1  # auto-created OK (Good)

    disc = client.post(
        "/api/products",
        json={"name": "Brake Disc", "description": "Cast iron rotor", "sku": "DISC-320"},
    )
    assert disc.status_code == 201

    assert len(client.get("/api/products").json()) == 2
    by_sku = client.get("/api/products", params={"search": "RIM-18"}).json()
    assert [p["name"] for p in by_sku] == ["Car Tyre Rim"]
    by_name = client.get("/api/products", params={"search": "brake"}).json()
    assert [p["name"] for p in by_name] == ["Brake Disc"]

    upd = client.patch(
        f"/api/products/{rim_data['id']}",
        json={"sku": "RIM-19-ALU", "image_url": None},
    )
    assert upd.status_code == 200
    assert upd.json()["sku"] == "RIM-19-ALU"
    assert upd.json()["image_url"] is None


def test_product_category_crud_and_ok_protection(client):
    product = client.post("/api/products", json={"name": "Steel Pipe"}).json()
    pid = product["id"]

    cats = client.get(f"/api/products/{pid}/categories").json()
    assert len(cats) == 1
    assert cats[0]["is_ok"] is True
    ok_id = cats[0]["id"]

    # Default OK category cannot be deleted
    del_ok = client.delete(f"/api/products/{pid}/categories/{ok_id}")
    assert del_ok.status_code == 409
    assert del_ok.json()["error"]["code"] == "cannot_delete_ok_category"

    # Add, update, and delete a defect category
    crack = client.post(f"/api/products/{pid}/categories", json={"name": "Crack"}).json()
    rust = client.post(f"/api/products/{pid}/categories", json={"name": "Rust"}).json()
    assert crack["is_ok"] is False

    renamed = client.patch(
        f"/api/products/{pid}/categories/{crack['id']}",
        json={"name": "Weld Crack", "description": "Seam crack"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Weld Crack"

    del_rust = client.delete(f"/api/products/{pid}/categories/{rust['id']}")
    assert del_rust.status_code == 204
    names = [c["name"] for c in client.get(f"/api/products/{pid}/categories").json()]
    assert names == ["OK (Good)", "Weld Crack"]


def test_category_delete_protection_and_force_and_isolation(client, make_image):
    p1 = client.post("/api/products", json={"name": "Brake Disc"}).json()
    p2 = client.post("/api/products", json={"name": "Engine Piston"}).json()

    c1 = client.post(f"/api/products/{p1['id']}/categories", json={"name": "Warping"}).json()
    c2 = client.post(f"/api/products/{p2['id']}/categories", json={"name": "Scoring"}).json()

    ds1 = client.post("/api/datasets", json={"product_id": p1["id"], "name": "Batch A"}).json()
    img1 = client.post(
        f"/api/datasets/{ds1['id']}/images",
        files={"file": png_part(make_image())},
    ).json()

    # Cross-product isolation: Piston's category cannot annotate Brake Disc's image
    bad_ann = client.put(
        f"/api/images/{img1['id']}/annotations",
        json={
            "result": "NG",
            "annotations": [{"category_id": c2["id"], "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}],
        },
    )
    assert bad_ann.status_code == 422

    # Annotate with Brake Disc's own category
    good_ann = client.put(
        f"/api/images/{img1['id']}/annotations",
        json={
            "result": "NG",
            "annotations": [{"category_id": c1["id"], "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}],
        },
    )
    assert good_ann.status_code == 200

    # Deleting referenced category is blocked unless force=true
    blocked = client.delete(f"/api/products/{p1['id']}/categories/{c1['id']}")
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "category_in_use"

    forced = client.delete(f"/api/products/{p1['id']}/categories/{c1['id']}", params={"force": "true"})
    assert forced.status_code == 204


def test_v2_database_migration_preserves_existing_products(tmp_path):
    db_path = tmp_path / "legacy_v2.db"
    raw = sqlite3.connect(db_path)
    raw.executescript(
        """
        CREATE TABLE app_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL COLLATE NOCASE UNIQUE,
            slug TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
            updated_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z'
        );
        INSERT INTO products (name, slug, description) VALUES ('Automotive Oil Filter', 'oil-filter', 'Existing');
        INSERT INTO app_meta (key, value) VALUES ('seed_v1_done', '2026-01-01T00:00:00Z');
        PRAGMA user_version = 2;
        """
    )
    raw.commit()
    raw.close()

    conn = connect(db_path)
    try:
        initialize_database(conn)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(products)").fetchall()}
        assert {"sku", "image_url"} <= cols
        rows = conn.execute("SELECT name, sku, image_url FROM products").fetchall()
        assert len(rows) == 1
        assert rows[0]["name"] == "Automotive Oil Filter"
        assert rows[0]["sku"] is None
        assert rows[0]["image_url"] is None
    finally:
        conn.close()
