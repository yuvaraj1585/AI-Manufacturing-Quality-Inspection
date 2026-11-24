"""Small, dependency-free helpers."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone


def utc_now_iso() -> str:
    """UTC timestamp, ISO-8601 with milliseconds, e.g. 2026-11-20T09:30:12.123Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text or "item"


def clean_original_filename(name: str | None) -> str:
    """Keep only the final path component and drop control characters.

    The cleaned name is stored for display only; files on disk always get generated names.
    """
    name = (name or "").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:255] or "unnamed"
