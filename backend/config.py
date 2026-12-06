"""Application settings.

Values come from environment variables (optionally loaded from a ``.env`` file in the
project root). All paths are resolved relative to the project root, so the project can
live anywhere on disk.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

APP_NAME = "AI Manufacturing Quality Inspection Platform"
APP_VERSION = "0.3.0"

PROJECT_OBJECTIVE = (
    "Develop a dynamic multi-product AI-based vision inspection platform capable of identifying "
    "and detecting manufacturing defects across diverse industrial products using image processing "
    "and deep learning. Each product maintains independent defect categories, datasets, models, "
    "and OK (Good) or NG (Defective) classifications with defect localization where applicable."
)

# Allowed upload types. Detected image format (from file content) -> canonical extension.
ALLOWED_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _number(name: str, default: float, cast=int):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from None


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


def _path(name: str, default: str, root: Path) -> Path:
    raw = os.getenv(name)
    path = Path(raw) if raw and raw.strip() else Path(default)
    return path if path.is_absolute() else root / path


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str
    environment: str
    debug: bool
    project_root: Path
    database_path: Path
    raw_dir: Path
    annotated_dir: Path
    processed_dir: Path
    trained_models_dir: Path
    inspection_results_dir: Path
    reports_dir: Path
    log_dir: Path
    log_level: str
    log_to_file: bool
    max_upload_mb: float
    max_batch_files: int
    max_image_pixels: int
    cors_origins: list[str]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @classmethod
    def from_env(cls, root: Path | None = None) -> "Settings":
        root = Path(root) if root else PROJECT_ROOT
        if root == PROJECT_ROOT:
            _load_dotenv(root / ".env")
        return cls(
            app_name=APP_NAME,
            app_version=APP_VERSION,
            environment=os.getenv("APP_ENV", "development"),
            debug=_bool("APP_DEBUG", False),
            project_root=root,
            database_path=_path("DATABASE_PATH", "data/inspection.db", root),
            raw_dir=_path("RAW_DATASET_DIR", "datasets/raw", root),
            annotated_dir=_path("ANNOTATED_DATASET_DIR", "datasets/annotated", root),
            processed_dir=_path("PROCESSED_DATASET_DIR", "datasets/processed", root),
            trained_models_dir=_path("TRAINED_MODELS_DIR", "trained_models", root),
            inspection_results_dir=_path("INSPECTION_RESULTS_DIR", "inspection_results", root),
            reports_dir=_path("REPORTS_DIR", "reports", root),
            log_dir=_path("LOG_DIR", "logs", root),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            log_to_file=_bool("LOG_TO_FILE", True),
            max_upload_mb=_number("MAX_UPLOAD_MB", 10.0, float),
            max_batch_files=_number("MAX_BATCH_FILES", 50, int),
            max_image_pixels=_number("MAX_IMAGE_PIXELS", 50_000_000, int),
            cors_origins=_list(
                "CORS_ORIGINS", ["http://localhost:5173", "http://127.0.0.1:5173"]
            ),
        )


def get_settings() -> Settings:
    return Settings.from_env()
