"""Pseudonymisation of platform identifiers (DIDs, handles, Discord user ids).

Identifiers become HMAC-SHA256 pseudonyms under a server-side key
(``HHD_PSEUDONYM_SALT``), as docs/11-ethics-privacy-compliance.md requires. The
key never enters the repository; destroying it makes re-identification
impossible, which is the planned end-of-project step.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from typing import Any

INSECURE_SALTS = frozenset({"", "change-me", "changeme"})

# Bluesky handles are domain names; Discord mentions are <@123> or <@!123>.
_HANDLE_RE = re.compile(r"(?<![\w@])@([a-zA-Z0-9](?:[a-zA-Z0-9-]{0,62}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9-]{1,63})+)")
_DISCORD_MENTION_RE = re.compile(r"<@!?(\d+)>")


def default_salt(settings: Any | None = None) -> str:
    """Key from ``settings.pseudonym_salt`` if present, else ``HHD_PSEUDONYM_SALT``."""
    value = getattr(settings, "pseudonym_salt", None) if settings is not None else None
    return str(value) if value else os.environ.get("HHD_PSEUDONYM_SALT", "")


def pseudonymise(did_or_id: str, salt: str = "") -> str:
    """HMAC-SHA256(key=salt, msg=id) hex, first 16 chars. Stable per deployment, not reversible."""
    digest = hmac.new(salt.encode("utf-8"), did_or_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest[:16]


def mention_token(identifier: str, salt: str = "") -> str:
    """Replacement text for a mention: ``@user_<8 hex>``."""
    return f"@user_{pseudonymise(identifier.lower(), salt)[:8]}"


def _apply_facets(text: str, facets: list[Any], salt: str) -> str:
    """Replace Bluesky mention facets (UTF-8 byte ranges) with pseudonymous tokens."""
    data = text.encode("utf-8")
    spans: list[tuple[int, int, str]] = []
    for facet in facets:
        if not isinstance(facet, dict):
            continue
        index = facet.get("index") or {}
        start, end = index.get("byteStart"), index.get("byteEnd")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(data):
            continue
        for feature in facet.get("features") or []:
            if isinstance(feature, dict) and str(feature.get("$type", "")).endswith("#mention") and feature.get("did"):
                spans.append((start, end, mention_token(str(feature["did"]), salt)))
                break
    if not spans:
        return text
    out = bytearray()
    cursor = 0
    for start, end, token in sorted(spans):
        if start < cursor:  # overlapping facets: keep the first
            continue
        out += data[cursor:start] + token.encode("utf-8")
        cursor = end
    out += data[cursor:]
    return out.decode("utf-8", errors="replace")


def scrub_mentions(text: str, salt: str = "", facets: list[Any] | None = None) -> str:
    """Replace @handles, Bluesky mention facets and Discord ``<@id>`` mentions with
    ``@user_<pseudonym>`` so no handle or platform id is ever written to storage."""
    if facets:
        text = _apply_facets(text, facets, salt)
    text = _DISCORD_MENTION_RE.sub(lambda m: mention_token(m.group(1), salt), text)
    return _HANDLE_RE.sub(lambda m: mention_token(m.group(1), salt), text)


__all__ = ["pseudonymise", "default_salt", "scrub_mentions", "mention_token", "INSECURE_SALTS"]
