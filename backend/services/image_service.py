"""Image upload, retrieval, removal and consistency checks."""
from __future__ import annotations

import logging
import os
import sqlite3
import uuid
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageOps

from backend.config import Settings
from backend.database import images as repo
from backend.errors import AppError, ConflictError, NotFoundError, StorageError, ValidationFailed
from backend.services import dataset_service
from backend.services.image_validation import read_limited, validate_image
from backend.services.storage import Storage
from backend.utils import clean_original_filename, utc_now_iso

logger = logging.getLogger("app.images")

THUMB_MIN, THUMB_MAX = 32, 1024


def to_public(image: dict, duplicate_of: int | None = None) -> dict:
    data = dict(image)
    data["file_url"] = f"/api/images/{image['id']}/file"
    data["thumbnail_url"] = f"/api/images/{image['id']}/thumbnail"
    data["duplicate_of"] = duplicate_of
    return data


def _clean_sample_id(sample_id: str | None) -> str | None:
    if sample_id is None:
        return None
    sample_id = sample_id.strip()
    if not sample_id:
        return None
    if len(sample_id) > 100 or any(ord(c) < 32 for c in sample_id):
        raise ValidationFailed("sample_id must be at most 100 characters, without control characters.")
    return sample_id


def _write_unique(directory: Path, extension: str, data: bytes) -> Path:
    """Write bytes to a brand-new file. Exclusive-create mode guarantees nothing is overwritten."""
    directory.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        path = directory / f"{uuid.uuid4().hex}{extension}"
        try:
            with open(path, "xb") as handle:
                handle.write(data)
            return path
        except FileExistsError:
            continue
        except OSError as exc:
            path.unlink(missing_ok=True)
            raise StorageError("The image could not be written to disk.") from exc
    raise StorageError("Could not generate a unique filename. Please retry.")


def upload_image(
    conn: sqlite3.Connection,
    settings: Settings,
    dataset: dict,
    filename: str | None,
    fileobj: BinaryIO,
    sample_id: str | None = None,
) -> dict:
    display_name = clean_original_filename(filename)
    sample_id = _clean_sample_id(sample_id)
    data = read_limited(fileobj, settings.max_upload_bytes, display_name)
    validated = validate_image(data, display_name, settings)

    storage = Storage(settings)
    directory = storage.raw_dir(dataset["product_id"], dataset["id"])
    path = _write_unique(directory, validated.extension, validated.data)
    now = utc_now_iso()
    duplicate_of = repo.find_duplicate(conn, dataset["id"], validated.sha256)
    try:
        with conn:
            image_id = repo.insert(
                conn,
                {
                    "dataset_id": dataset["id"],
                    "product_id": dataset["product_id"],
                    "original_filename": display_name,
                    "stored_filename": path.name,
                    "relative_path": storage.relative_raw_path(path),
                    "file_size": validated.size,
                    "width": validated.width,
                    "height": validated.height,
                    "format": validated.format,
                    "sha256": validated.sha256,
                    "sample_id": sample_id,
                    "label_status": "unlabelled",
                    "uploaded_at": now,
                    "updated_at": now,
                },
            )
    except Exception:
        path.unlink(missing_ok=True)  # never leave a file the database does not know about
        raise
    logger.info("image uploaded", extra={"image_id": image_id, "dataset_id": dataset["id"], "bytes": validated.size})
    return to_public(repo.get(conn, image_id), duplicate_of)


def upload_images(conn, settings: Settings, dataset_id: int, files: list[tuple[str | None, BinaryIO]], sample_id=None) -> dict:
    dataset = dataset_service.get_dataset(conn, dataset_id)
    if len(files) > settings.max_batch_files:
        raise ValidationFailed(
            f"Too many files: {len(files)}. Upload at most {settings.max_batch_files} files at a time.",
            code="too_many_files",
        )
    accepted, rejected = [], []
    for filename, fileobj in files:
        try:
            accepted.append(upload_image(conn, settings, dataset, filename, fileobj, sample_id))
        except AppError as exc:
            rejected.append({"filename": clean_original_filename(filename), "code": exc.code, "message": exc.message})
        except Exception:
            logger.exception("unexpected upload failure")
            rejected.append(
                {"filename": clean_original_filename(filename), "code": "internal_error", "message": "Unexpected error while saving this file."}
            )
    return {
        "accepted": accepted,
        "rejected": rejected,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
    }


def upload_single(conn, settings: Settings, dataset_id: int, filename: str | None, fileobj: BinaryIO, sample_id=None) -> dict:
    dataset = dataset_service.get_dataset(conn, dataset_id)
    return upload_image(conn, settings, dataset, filename, fileobj, sample_id)


def get_image(conn, image_id: int) -> dict:
    image = repo.get(conn, image_id)
    if not image:
        raise NotFoundError(f"Image {image_id} was not found.")
    return image


def get_public_image(conn, image_id: int) -> dict:
    return to_public(get_image(conn, image_id))


def search_images(conn, **filters) -> dict:
    limit, offset = filters.get("limit", 50), filters.get("offset", 0)
    rows, total = repo.search(conn, **filters)
    return {"items": [to_public(r) for r in rows], "total": total, "limit": limit, "offset": offset}


def update_image(conn, image_id: int, fields: dict) -> dict:
    get_image(conn, image_id)
    if "sample_id" in fields:
        fields = {**fields, "sample_id": _clean_sample_id(fields["sample_id"])}
    with conn:
        repo.update(conn, image_id, fields, utc_now_iso())
    return to_public(repo.get(conn, image_id))


def delete_image(conn, settings: Settings, image_id: int) -> dict:
    """Remove the database row and the file together.

    The row is deleted inside a transaction and the file is removed before the commit; if the
    file cannot be removed (for example it is locked on Windows) the row is restored. A file that
    is already missing is fine - the point is that neither record nor file remains.
    """
    image = get_image(conn, image_id)
    storage = Storage(settings)
    file_was_missing = False
    try:
        path = storage.resolve_raw(image["relative_path"])
        with conn:
            repo.delete(conn, image_id)
            file_was_missing = not path.is_file()
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                raise ConflictError(
                    "The image file is in use and could not be removed. Nothing was deleted.", code="file_in_use"
                ) from exc
    except ValueError:
        raise StorageError("Stored image path is invalid; nothing was deleted.") from None
    storage.remove_thumbnails(image["product_id"], image["dataset_id"], image_id)
    logger.info("image deleted", extra={"image_id": image_id, "file_was_missing": file_was_missing})
    return {"deleted": True, "image_id": image_id, "file_was_missing": file_was_missing}


def raw_file_path(conn, settings: Settings, image_id: int) -> tuple[Path, dict]:
    image = get_image(conn, image_id)
    path = Storage(settings).resolve_raw(image["relative_path"])
    if not path.is_file():
        raise NotFoundError("The image record exists but its file is missing on disk.", code="file_missing")
    return path, image


def _flatten_on_white(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return img.convert("RGB")


def thumbnail_path(conn, settings: Settings, image_id: int, size: int = 256) -> Path:
    """Return a cached JPEG preview, generating it into datasets/processed (raw stays untouched)."""
    size = max(THUMB_MIN, min(THUMB_MAX, size))
    source, image = raw_file_path(conn, settings, image_id)
    folder = Storage(settings).thumbnail_dir(image["product_id"], image["dataset_id"])
    target = folder / f"{image_id}_{size}.jpg"
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / f"{image_id}_{size}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with Image.open(source) as img:
            img = ImageOps.exif_transpose(img)
            img.thumbnail((size, size))
            _flatten_on_white(img).save(temp, format="JPEG", quality=85)
        os.replace(temp, target)
    except Exception as exc:
        temp.unlink(missing_ok=True)
        raise StorageError("The preview could not be generated.") from exc
    return target


def consistency_check(conn, settings: Settings, dataset_id: int) -> dict:
    """Compare database records with files on disk for one dataset (read-only)."""
    dataset = dataset_service.get_dataset(conn, dataset_id)
    storage = Storage(settings)
    rows = repo.for_dataset(conn, dataset_id)

    missing_files = []
    for row in rows:
        try:
            exists = storage.resolve_raw(row["relative_path"]).is_file()
        except ValueError:
            exists = False
        if not exists:
            missing_files.append({"image_id": row["id"], "stored_filename": row["stored_filename"]})

    folder = storage.raw_dir(dataset["product_id"], dataset_id)
    known = {r["stored_filename"] for r in rows}
    on_disk = {p.name for p in folder.iterdir() if p.is_file()} if folder.is_dir() else set()
    orphans = sorted(on_disk - known)
    return {
        "dataset_id": dataset_id,
        "records_checked": len(rows),
        "missing_files": missing_files,
        "orphan_files": orphans,
        "consistent": not missing_files and not orphans,
    }
