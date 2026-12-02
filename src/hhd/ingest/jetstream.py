"""Bluesky Jetstream consumer (stage 1).

``parse_jetstream_event`` turns one Jetstream JSON object into a ``PostRecord``;
``run_jetstream`` tails the websocket with reconnect and cursor checkpoints.
Both the parser and the cursor logic are testable without a network.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterable, Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hhd.config import Settings
from hhd.ingest.pseudonym import default_salt, pseudonymise
from hhd.schemas import PostRecord

log = logging.getLogger(__name__)

POST_COLLECTION = "app.bsky.feed.post"
CHECKPOINT_EVERY = 1000
MAX_BACKOFF_S = 60.0

Handler = Callable[[PostRecord], Awaitable[None]]


def parse_at_uri(uri: str) -> tuple[str, str, str] | None:
    """``at://did:plc:abc/app.bsky.feed.post/rkey`` -> (did, collection, rkey)."""
    if not uri.startswith("at://"):
        return None
    parts = uri[len("at://") :].split("/")
    if len(parts) != 3 or not all(parts):
        return None
    return parts[0], parts[1], parts[2]


def _parse_created_at(value: Any, fallback_us: Any) -> datetime:
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            pass
    if isinstance(fallback_us, int | float):
        return datetime.fromtimestamp(fallback_us / 1_000_000, tz=UTC)
    return datetime.now(UTC)


def _is_english(record: dict[str, Any]) -> bool:
    langs = record.get("langs")
    if not langs:
        return True
    return any(str(lang).lower().startswith("en") for lang in langs)


def parse_jetstream_event(obj: dict[str, Any], salt: str = "") -> PostRecord | None:
    """Return a ``PostRecord`` for a create of an English ``app.bsky.feed.post``, else None."""
    if obj.get("kind") != "commit":
        return None
    commit = obj.get("commit") or {}
    if commit.get("operation") != "create" or commit.get("collection") != POST_COLLECTION:
        return None
    record = commit.get("record") or {}
    did = obj.get("did")
    rkey = commit.get("rkey")
    text = record.get("text")
    if not did or not rkey or not isinstance(text, str) or not text.strip():
        return None
    if not _is_english(record):
        return None

    reply = record.get("reply") or {}
    parent_uri = (reply.get("parent") or {}).get("uri")
    root_uri = (reply.get("root") or {}).get("uri")
    parent_author: str | None = None
    if parent_uri:
        parsed = parse_at_uri(parent_uri)
        if parsed:
            parent_author = pseudonymise(parsed[0], salt)

    uri = f"at://{did}/{POST_COLLECTION}/{rkey}"
    return PostRecord(
        post_id=uri,
        platform="bluesky",
        author_id=pseudonymise(did, salt),
        text=text,
        created_at=_parse_created_at(record.get("createdAt"), obj.get("time_us")),
        reply_parent=parent_uri,
        reply_root=root_uri,
        parent_author_id=parent_author,
        uri=uri,
        cid=commit.get("cid"),
    )


# -- cursor ------------------------------------------------------------------


def read_cursor(path: str | Path) -> int | None:
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    try:
        return int(raw)
    except ValueError:
        log.warning("jetstream: bad cursor file %s (%r); starting live", p, raw)
        return None


def write_cursor(path: str | Path, cursor: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(str(cursor), encoding="utf-8")
    tmp.replace(p)


def build_url(base_url: str, cursor: int | None) -> str:
    url = f"{base_url}?wantedCollections={POST_COLLECTION}"
    if cursor is not None:
        url += f"&cursor={cursor}"
    return url


class CursorState:
    """Tracks the last ``time_us`` and checkpoints every ``every`` events."""

    def __init__(self, path: str | Path, every: int = CHECKPOINT_EVERY) -> None:
        self.path = Path(path)
        self.every = max(1, every)
        self.cursor: int | None = read_cursor(path)
        self.events = 0
        self.checkpoints = 0

    def advance(self, time_us: Any) -> None:
        if isinstance(time_us, int):
            self.cursor = time_us
        self.events += 1
        if self.events % self.every == 0:
            self.flush()

    def flush(self) -> None:
        if self.cursor is not None:
            write_cursor(self.path, self.cursor)
            self.checkpoints += 1


async def consume(
    messages: AsyncIterable[str | bytes],
    handler: Handler,
    state: CursorState,
    salt: str = "",
) -> int:
    """Feed every message from ``messages`` through the parser and handler.
    Returns the number of posts handled."""
    handled = 0
    async for raw in messages:
        try:
            obj = json.loads(raw)
        except (TypeError, ValueError):
            log.warning("jetstream: skipping undecodable frame")
            continue
        state.advance(obj.get("time_us"))
        post = parse_jetstream_event(obj, salt)
        if post is None:
            continue
        try:
            await handler(post)
            handled += 1
        except Exception:
            log.exception("jetstream: handler failed for %s", post.post_id)
    return handled


async def run_jetstream(
    settings: Settings,
    handler: Handler,
    cursor_path: str | Path | None = None,
    *,
    max_reconnects: int | None = None,
) -> None:
    """Tail Jetstream forever (or until ``max_reconnects`` failures) with exponential backoff."""
    import websockets

    state = CursorState(cursor_path or settings.jetstream_cursor_path)
    salt = default_salt(settings)
    backoff = 1.0
    failures = 0
    while True:
        url = build_url(settings.jetstream_url, state.cursor)
        try:
            async with websockets.connect(url, max_size=None) as ws:
                log.info("jetstream: connected to %s", url)
                backoff = 1.0
                await consume(ws, handler, state, salt)
        except asyncio.CancelledError:
            state.flush()
            raise
        except Exception as exc:
            failures += 1
            state.flush()
            log.warning("jetstream: connection lost (%s); reconnecting in %.0fs", exc, backoff)
            if max_reconnects is not None and failures >= max_reconnects:
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF_S)


__all__ = [
    "parse_jetstream_event",
    "parse_at_uri",
    "run_jetstream",
    "consume",
    "CursorState",
    "read_cursor",
    "write_cursor",
    "build_url",
    "POST_COLLECTION",
    "CHECKPOINT_EVERY",
]
