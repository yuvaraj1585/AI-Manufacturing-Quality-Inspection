"""Validation of uploaded images: size, type, and integrity (checked from file content)."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError

from backend.config import ALLOWED_EXTENSIONS, ALLOWED_FORMATS, Settings
from backend.errors import FileTooLargeError, InvalidImageError, UnsupportedFileTypeError

_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class ValidatedImage:
    data: bytes
    format: str
    extension: str
    width: int
    height: int
    size: int
    sha256: str


def read_limited(fileobj: BinaryIO, max_bytes: int, filename: str) -> bytes:
    """Read an upload fully, but stop as soon as it exceeds the configured limit."""
    buffer = bytearray()
    while True:
        chunk = fileobj.read(_CHUNK)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise FileTooLargeError(
                f"'{filename}' is larger than the {max_bytes / 1024 / 1024:g} MB upload limit.",
                details={"max_bytes": max_bytes},
            )
    return bytes(buffer)


def validate_image(data: bytes, filename: str, settings: Settings) -> ValidatedImage:
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"'{filename}' has an unsupported file type. Allowed types: JPG, JPEG, PNG, WEBP.",
            details={"allowed_extensions": list(ALLOWED_EXTENSIONS)},
        )
    if not data:
        raise InvalidImageError(f"'{filename}' is empty.")
    if len(data) > settings.max_upload_bytes:
        raise FileTooLargeError(
            f"'{filename}' is larger than the {settings.max_upload_mb:g} MB upload limit.",
            details={"max_bytes": settings.max_upload_bytes},
        )

    try:
        with Image.open(io.BytesIO(data)) as probe:
            detected = probe.format
            width, height = probe.size
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise InvalidImageError(f"'{filename}' is not a readable image. The file may be corrupted.") from None

    if detected not in ALLOWED_FORMATS:
        raise UnsupportedFileTypeError(
            f"'{filename}' contains {detected or 'unknown'} image data. Only JPEG, PNG and WEBP are accepted.",
            details={"detected_format": detected},
        )
    if width <= 0 or height <= 0:
        raise InvalidImageError(f"'{filename}' has invalid dimensions.")
    if width * height > settings.max_image_pixels:
        raise InvalidImageError(
            f"'{filename}' is {width}x{height}px, which exceeds the {settings.max_image_pixels:,} pixel limit."
        )

    # Fully decode once so truncated or corrupt files are rejected now, not at training time.
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
    except Exception:
        raise InvalidImageError(f"'{filename}' is corrupted or truncated and cannot be decoded.") from None

    return ValidatedImage(
        data=data,
        format=detected,
        extension=ALLOWED_FORMATS[detected],
        width=width,
        height=height,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )
