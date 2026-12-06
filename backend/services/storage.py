"""File-system layout for datasets. The only module that knows where files live.

    datasets/raw/p<product_id>/d<dataset_id>/<uuid>.<ext>        original uploads (never modified)
    datasets/annotated/p<product_id>/d<dataset_id>/              reserved for the annotation stage
    datasets/processed/p<product_id>/d<dataset_id>/thumbnails/   generated previews
    datasets/processed/p<product_id>/d<dataset_id>/splits/       reserved for train/val/test export

IDs (not names) are used in paths so renaming a product or dataset never moves files.
"""
from __future__ import annotations

import logging
from pathlib import Path

from backend.config import Settings

logger = logging.getLogger("app.storage")


class Storage:
    def __init__(self, settings: Settings):
        self.settings = settings

    @staticmethod
    def _rel(product_id: int, dataset_id: int) -> Path:
        return Path(f"p{product_id}") / f"d{dataset_id}"

    def raw_dir(self, product_id: int, dataset_id: int) -> Path:
        return self.settings.raw_dir / self._rel(product_id, dataset_id)

    def annotated_dir(self, product_id: int, dataset_id: int) -> Path:
        return self.settings.annotated_dir / self._rel(product_id, dataset_id)

    def processed_dir(self, product_id: int, dataset_id: int) -> Path:
        return self.settings.processed_dir / self._rel(product_id, dataset_id)

    def thumbnail_dir(self, product_id: int, dataset_id: int) -> Path:
        return self.processed_dir(product_id, dataset_id) / "thumbnails"

    def exports_dir(self, product_id: int, dataset_id: int) -> Path:
        return self.processed_dir(product_id, dataset_id) / "exports"

    def resolve_export_zip(self, product_id: int, dataset_id: int, export_id: str) -> Path:
        """Resolve an export ZIP path inside the dataset's exports directory, preventing traversal."""
        base = self.exports_dir(product_id, dataset_id).resolve()
        candidate = (base / f"{export_id}.zip").resolve()
        if candidate.parent != base:
            raise ValueError("Path escapes the dataset exports directory")
        return candidate

    def ensure_dataset_dirs(self, product_id: int, dataset_id: int) -> None:
        for path in (
            self.raw_dir(product_id, dataset_id),
            self.annotated_dir(product_id, dataset_id),
            self.processed_dir(product_id, dataset_id) / "splits",
            self.thumbnail_dir(product_id, dataset_id),
        ):
            path.mkdir(parents=True, exist_ok=True)

    def relative_raw_path(self, path: Path) -> str:
        return path.relative_to(self.settings.raw_dir).as_posix()

    def resolve_raw(self, relative_path: str) -> Path:
        """Turn a stored relative path into an absolute one, refusing to leave raw_dir."""
        base = self.settings.raw_dir.resolve()
        candidate = (base / relative_path).resolve()
        if base != candidate and base not in candidate.parents:
            raise ValueError("Path escapes the raw dataset directory")
        return candidate

    def remove_thumbnails(self, product_id: int, dataset_id: int, image_id: int) -> None:
        folder = self.thumbnail_dir(product_id, dataset_id)
        if folder.is_dir():
            for thumb in folder.glob(f"{image_id}_*.jpg"):
                try:
                    thumb.unlink()
                except OSError:
                    logger.warning("could not remove thumbnail", extra={"file": thumb.name})

    def remove_dataset_dirs_if_empty(self, product_id: int, dataset_id: int) -> None:
        for path in (
            self.thumbnail_dir(product_id, dataset_id),
            self.processed_dir(product_id, dataset_id) / "splits",
            self.processed_dir(product_id, dataset_id),
            self.annotated_dir(product_id, dataset_id),
            self.raw_dir(product_id, dataset_id),
        ):
            try:
                path.rmdir()  # only succeeds when empty, so user files are never lost
            except OSError:
                pass
