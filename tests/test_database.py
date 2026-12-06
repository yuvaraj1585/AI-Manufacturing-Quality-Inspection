import sqlite3

from backend.database.connection import connect
from backend.database.schema import TABLES, initialize_database
from backend.services import product_service

FIXTURE_DEFECTS = ["Scratch", "Dent", "Crack"]


def test_database_initialization_creates_all_tables(client, settings):
    assert settings.database_path.is_file()
    conn = sqlite3.connect(settings.database_path)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert set(TABLES) <= tables


def test_product_and_defect_categories_are_configured(client, oil_filter):
    categories = client.get(f"/api/products/{oil_filter['id']}/categories").json()
    assert [c["name"] for c in categories if not c["is_ok"]] == FIXTURE_DEFECTS
    assert [c["name"] for c in categories if c["is_ok"]] == ["OK (Good)"]


def test_no_fake_results_are_seeded(settings, client):
    conn = sqlite3.connect(settings.database_path)
    for table in ("products", "datasets", "dataset_images", "training_jobs", "trained_models", "inspection_records"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    conn.close()


def test_initialization_is_idempotent(settings, client):
    conn = connect(settings.database_path)
    try:
        initialize_database(conn)
        initialize_database(conn)
        assert conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM defect_categories").fetchone()[0] == 0

        product_service.create_product(conn, "Configurable Part")
        initialize_database(conn)
        assert conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM defect_categories").fetchone()[0] == 1
    finally:
        conn.close()


def test_foreign_keys_are_enforced(settings, client):
    conn = connect(settings.database_path)
    try:
        conn.execute("INSERT INTO datasets (product_id, name) VALUES (9999, 'orphan')")
        raised = False
    except sqlite3.IntegrityError:
        raised = True
    conn.close()
    assert raised
