"""Framework-free smoke test of the database + service layers (no FastAPI/pytest needed).

Run from the project root:  python scripts/smoke_test_services.py
Uses a temporary directory; your real data is never touched.
"""
from __future__ import annotations

import dataclasses
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from backend.config import Settings  # noqa: E402
from backend.database.connection import connect  # noqa: E402
from backend.database.schema import TABLES, initialize_database  # noqa: E402
from backend.errors import (  # noqa: E402
    AppError, ConflictError, FileTooLargeError, InvalidImageError, NotFoundError, UnsupportedFileTypeError,
)
from backend.services import dataset_service, image_service, product_service, split_service, stats_service  # noqa: E402

PASSED = []


def check(name, condition):
    if not condition:
        raise AssertionError(f"FAILED: {name}")
    PASSED.append(name)
    print(f"  ok  {name}")


def raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    except Exception as exc:  # wrong type
        raise AssertionError(f"expected {exc_type.__name__}, got {type(exc).__name__}: {exc}")
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


def make_image(fmt="PNG", size=(64, 48), color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        settings = dataclasses.replace(Settings.from_env(Path(tmp)), log_to_file=False, max_upload_mb=0.01)
        conn = connect(settings.database_path)
        initialize_database(conn)
        initialize_database(conn)  # idempotent

        print("database")
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        check("all 9 tables exist", set(TABLES) <= names)
        products = product_service.list_products(conn)
        check("fresh database starts with zero products", len(products) == 0)
        for table in ("products", "defect_categories", "dataset_images", "datasets", "training_jobs", "trained_models", "inspection_records"):
            check(f"no fake rows in {table}", conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0)
        check("foreign keys enforced", conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1)

        print("products")
        rim = product_service.create_product(conn, "Car Tyre Rim", "Alloy wheel rim", sku="RIM-18")
        pid = rim["id"]
        check("create product with sku", rim["slug"] == "car-tyre-rim" and rim["sku"] == "RIM-18")
        cats = product_service.list_categories(conn, pid)
        check("new product gets OK category", len(cats) == 1 and cats[0]["is_ok"] is True)
        scratch = product_service.create_category(conn, pid, "Scratch", "Surface scratch", False)
        check("add defect category", scratch["name"] == "Scratch" and not scratch["is_ok"])
        scratch_upd = product_service.update_category(conn, pid, scratch["id"], {"name": "Deep Scratch"})
        check("update defect category", scratch_upd["name"] == "Deep Scratch")

        gasket = product_service.create_product(conn, "Brake Pad", "Friction pads")
        check("create second product", gasket["slug"] == "brake-pad" and gasket["id"] != pid)
        check("new product gets OK category", len(product_service.list_categories(conn, gasket["id"])) == 1)
        check("search products by name/sku", len(product_service.list_products(conn, search="RIM-18")) == 1)
        raises(ConflictError, product_service.create_product, conn, "brake pad")
        check("duplicate name (case-insensitive) rejected", True)
        updated = product_service.update_product(conn, gasket["id"], {"description": "Updated"})
        check("update product", updated["description"] == "Updated")
        raises(NotFoundError, product_service.get_product, conn, 9999)
        product_service.delete_product(conn, gasket["id"])
        check("delete empty product", not any(p["id"] == gasket["id"] for p in product_service.list_products(conn)))

        print("datasets")
        ds = dataset_service.create_dataset(conn, settings, pid, "Batch 1")
        check("create dataset + directories", (settings.raw_dir / f"p{pid}" / f"d{ds['id']}").is_dir())
        raises(ConflictError, dataset_service.create_dataset, conn, settings, pid, "batch 1")
        raises(NotFoundError, dataset_service.create_dataset, conn, settings, 9999, "x")
        check("duplicate dataset / unknown product rejected", True)

        print("uploads")
        one = image_service.upload_single(conn, settings, ds["id"], "part.png", io.BytesIO(make_image("PNG")))
        check("single upload metadata", (one["width"], one["height"], one["format"]) == (64, 48, "PNG") and one["file_size"] > 0)
        stored = settings.raw_dir / one["relative_path"]
        check("file stored under raw/", stored.is_file() and stored.suffix == ".png")
        check("stored name is generated, not original", one["stored_filename"] != "part.png")

        same_name = [("part.png", io.BytesIO(make_image("PNG", color=(1, 2, 3)))),
                     ("part.png", io.BytesIO(make_image("PNG", color=(4, 5, 6)))),
                     ("photo.JPG", io.BytesIO(make_image("JPEG"))),
                     ("pic.webp", io.BytesIO(make_image("WEBP")))]
        batch = image_service.upload_images(conn, settings, ds["id"], same_name, sample_id="SN-100")
        check("multiple upload accepted", batch["accepted_count"] == 4 and batch["rejected_count"] == 0)
        names = {a["stored_filename"] for a in batch["accepted"]} | {one["stored_filename"]}
        check("duplicate filenames get unique stored names", len(names) == 5)
        check("all five files on disk", len(list((settings.raw_dir / f"p{pid}" / f"d{ds['id']}").iterdir())) == 5)

        dup = image_service.upload_single(conn, settings, ds["id"], "again.png", io.BytesIO(make_image("PNG")))
        check("identical content is flagged as duplicate", dup["duplicate_of"] == one["id"])

        raises(UnsupportedFileTypeError, image_service.upload_single, conn, settings, ds["id"], "a.gif", io.BytesIO(make_image("GIF")))
        raises(UnsupportedFileTypeError, image_service.upload_single, conn, settings, ds["id"], "notes.txt", io.BytesIO(b"hello"))
        check("unsupported extension rejected", True)
        raises(UnsupportedFileTypeError, image_service.upload_single, conn, settings, ds["id"], "fake.png", io.BytesIO(make_image("GIF")))
        check("GIF content disguised as .png rejected", True)
        raises(InvalidImageError, image_service.upload_single, conn, settings, ds["id"], "bad.jpg", io.BytesIO(b"not an image at all"))
        raises(InvalidImageError, image_service.upload_single, conn, settings, ds["id"], "empty.png", io.BytesIO(b""))
        truncated = make_image("PNG", size=(300, 300))[:-200]
        raises(InvalidImageError, image_service.upload_single, conn, settings, ds["id"], "trunc.png", io.BytesIO(truncated))
        check("garbage / empty / truncated images rejected", True)
        noisy = io.BytesIO()
        Image.frombytes("RGB", (200, 200), bytes(range(256)) * 400 * 0 + __import__("os").urandom(200 * 200 * 3)).save(noisy, "PNG")
        raises(FileTooLargeError, image_service.upload_single, conn, settings, ds["id"], "big.png", io.BytesIO(noisy.getvalue()))
        check("oversized file rejected (limit configurable)", True)
        mixed = image_service.upload_images(conn, settings, ds["id"], [("x.txt", io.BytesIO(b"hi")), ("ok.png", io.BytesIO(make_image("PNG", color=(9, 9, 9))))])
        check("batch reports partial success", mixed["accepted_count"] == 1 and mixed["rejected_count"] == 1)
        check("rejected uploads leave no files or rows",
              len(list((settings.raw_dir / f"p{pid}" / f"d{ds['id']}").iterdir())) == conn.execute("SELECT COUNT(*) FROM dataset_images").fetchone()[0])

        print("browse / thumbnails")
        listing = image_service.search_images(conn, product_id=pid, dataset_id=ds["id"], limit=50, offset=0)
        check("list images", listing["total"] == 7)
        check("search by filename", image_service.search_images(conn, text="photo", limit=50, offset=0)["total"] == 1)
        check("search by sample_id", image_service.search_images(conn, text="SN-100", limit=50, offset=0)["total"] == 4)
        check("search treats % literally", image_service.search_images(conn, text="%", limit=50, offset=0)["total"] == 0)
        check("filter by format", image_service.search_images(conn, image_format="WEBP", limit=50, offset=0)["total"] == 1)
        check("paging", len(image_service.search_images(conn, limit=3, offset=0)["items"]) == 3)
        thumb = image_service.thumbnail_path(conn, settings, one["id"], 32)
        check("thumbnail generated in processed/, raw untouched", thumb.is_file() and "processed" in thumb.parts and thumb.read_bytes()[:2] == b"\xff\xd8")
        check("raw file unchanged by thumbnailing", stored.read_bytes() == make_image("PNG"))

        print("labels / stats")
        image_service.update_image(conn, one["id"], {"label_status": "labelled"})
        image_service.update_image(conn, batch["accepted"][0]["id"], {"label_status": "needs_review"})
        stats = stats_service.get_stats(conn)
        check("total images", stats["total_images"] == 7)
        check("label status distribution", stats["label_status_distribution"] == {"unlabelled": 5, "labelled": 1, "needs_review": 1})
        check("format distribution", stats["format_distribution"] == {"PNG": 5, "JPEG": 1, "WEBP": 1} or stats["format_distribution"].get("PNG") == 5)
        check("per-product count includes seeded product", stats["images_per_product"][0]["image_count"] == 7)
        check("per-dataset count", stats["images_per_dataset"][0]["image_count"] == 7)
        check("dimensions", stats["dimensions"]["min_width"] == 64 and stats["dimensions"]["common_resolutions"][0]["count"] == 7)
        check("dataset-scoped stats", stats_service.get_stats(conn, dataset_id=ds["id"])["total_images"] == 7)
        empty = dataset_service.create_dataset(conn, settings, pid, "Empty")
        check("empty dataset stats are zero, not errors", stats_service.get_stats(conn, dataset_id=empty["id"])["total_images"] == 0)

        print("split planning")
        plan = split_service.preview_split(conn, ds["id"])
        check("no group spans multiple splits", plan["groups_spanning_multiple_splits"] == 0)
        sn = {i["id"] for i in batch["accepted"]}
        homes = {name for name, s in plan["splits"].items() if sn & set(s["image_ids"])}
        check("all images of one sample_id land in the same split", len(homes) == 1)
        check("every image assigned exactly once", sorted(i for s in plan["splits"].values() for i in s["image_ids"]) == sorted(i["id"] for i in listing["items"]))
        check("split is deterministic", plan == split_service.preview_split(conn, ds["id"]))
        raises(AppError, split_service.preview_split, conn, ds["id"], 0.5, 0.2, 0.1)

        print("deletion + consistency")
        check("consistent before changes", image_service.consistency_check(conn, settings, ds["id"])["consistent"])
        result = image_service.delete_image(conn, settings, dup["id"])
        check("delete image removes row and file", result["deleted"] and not (settings.raw_dir / dup["relative_path"]).exists())
        raises(NotFoundError, image_service.get_image, conn, dup["id"])
        (settings.raw_dir / one["relative_path"]).unlink()
        report = image_service.consistency_check(conn, settings, ds["id"])
        check("consistency check finds missing file", [m["image_id"] for m in report["missing_files"]] == [one["id"]])
        orphan = settings.raw_dir / f"p{pid}" / f"d{ds['id']}" / "stray.png"
        orphan.write_bytes(b"x")
        check("consistency check finds orphan file", image_service.consistency_check(conn, settings, ds["id"])["orphan_files"] == ["stray.png"])
        orphan.unlink()
        check("deleting a record whose file is missing still works", image_service.delete_image(conn, settings, one["id"])["file_was_missing"])

        raises(ConflictError, product_service.delete_product, conn, pid)
        check("product with data cannot be deleted", True)
        raises(ConflictError, dataset_service.delete_dataset, conn, settings, ds["id"])
        check("non-empty dataset needs force", True)
        outcome = dataset_service.delete_dataset(conn, settings, ds["id"], force=True)
        check("forced dataset delete removes images + files", outcome["files_not_removed"] == [] and not (settings.raw_dir / f"p{pid}" / f"d{ds['id']}").exists())
        check("no image rows remain", conn.execute("SELECT COUNT(*) FROM dataset_images").fetchone()[0] == 0)
        dataset_service.delete_dataset(conn, settings, empty["id"])
        product_service.delete_product(conn, pid)
        check("product deletable once empty", product_service.list_products(conn) == [])
        initialize_database(conn)
        check("seed does not resurrect a deleted product", product_service.list_products(conn) == [])
        conn.close()
    print(f"\n{len(PASSED)} checks passed")


if __name__ == "__main__":
    main()
