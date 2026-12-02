"""Pseudonymisation of platform identifiers (DIDs, Discord user ids)."""

from __future__ import annotations

import hashlib
import os
from typing import Any


def default_salt(settings: Any | None = None) -> str:
    """Salt from ``settings.pseudonym_salt`` if present, else ``HHD_PSEUDONYM_SALT``."""
    value = getattr(settings, "pseudonym_salt", None) if settings is not None else None
    return str(value) if value else os.environ.get("HHD_PSEUDONYM_SALT", "")


def pseudonymise(did_or_id: str, salt: str = "") -> str:
    """sha256(salt + id) hex, first 16 chars. Stable per deployment, not reversible."""
    digest = hashlib.sha256(f"{salt}{did_or_id}".encode()).hexdigest()
    return digest[:16]


__all__ = ["pseudonymise", "default_salt"]
