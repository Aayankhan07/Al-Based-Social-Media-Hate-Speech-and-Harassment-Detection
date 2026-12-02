"""Bluesky Jetstream consumer (stage 1).

``parse_jetstream_event`` turns one Jetstream JSON object into a ``PostRecord``;
``parse_delete_event`` recognises post deletions; ``consume`` drives both from
any async stream of frames. ``run_jetstream`` tails the live websocket (behind
the ethics-approval gate) and ``replay_file`` feeds a recorded JSONL file
through exactly the same ``consume`` path, so the offline drill exercises the
code that will run live.

Only these fields survive parsing: the post URI and CID, text (with mentions
replaced by pseudonyms), ``createdAt``, ``reply.parent`` and ``reply.root``
URIs, and the HMAC pseudonyms of the author and the parent author. Handles,
display names, embeds, media and everything else in the record are dropped.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hhd.config import Settings
from hhd.ingest.pseudonym import INSECURE_SALTS, default_salt, pseudonymise, scrub_mentions
from hhd.schemas import PostRecord

log = logging.getLogger(__name__)

POST_COLLECTION = "app.bsky.feed.post"
CHECKPOINT_EVERY = 1000
CHECKPOINT_INTERVAL_S = 30.0
MAX_BACKOFF_S = 60.0

Handler = Callable[[PostRecord], Awaitable[Any]]
DeleteHandler = Callable[[str], Awaitable[Any]]
GapHandler = Callable[[int, int], Awaitable[Any] | None]


class LiveIngestNotApproved(RuntimeError):
    """Raised when live collection is requested without a recorded ethics approval."""


def live_ingest_problems(settings: Settings) -> list[str]:
    """Reasons live collection must not start. Empty means the gate is open."""
    problems: list[str] = []
    if not settings.live_ingest_approved:
        problems.append("HHD_LIVE_INGEST_APPROVED is not true")
    if not settings.ethics_approval_ref.strip():
        problems.append("HHD_ETHICS_APPROVAL_REF is empty (record the ethics approval reference)")
    if default_salt(settings) in INSECURE_SALTS:
        problems.append("HHD_PSEUDONYM_SALT is unset or a placeholder")
    return problems


def require_live_ingest_approved(settings: Settings) -> None:
    problems = live_ingest_problems(settings)
    if problems:
        raise LiveIngestNotApproved("live ingest refused: " + "; ".join(problems))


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
    facets = record.get("facets") if isinstance(record.get("facets"), list) else None
    return PostRecord(
        post_id=uri,
        platform="bluesky",
        author_id=pseudonymise(did, salt),
        text=scrub_mentions(text, salt, facets),
        created_at=_parse_created_at(record.get("createdAt"), obj.get("time_us")),
        reply_parent=parent_uri,
        reply_root=root_uri,
        parent_author_id=parent_author,
        uri=uri,
        cid=commit.get("cid"),
    )


def parse_delete_event(obj: dict[str, Any]) -> str | None:
    """Return the ``at://`` URI of a deleted post, else None."""
    if obj.get("kind") != "commit":
        return None
    commit = obj.get("commit") or {}
    if commit.get("operation") != "delete" or commit.get("collection") != POST_COLLECTION:
        return None
    did, rkey = obj.get("did"), commit.get("rkey")
    if not did or not rkey:
        return None
    return f"at://{did}/{POST_COLLECTION}/{rkey}"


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
    """Tracks the last ``time_us`` and checkpoints it to ``path`` every
    ``interval_s`` seconds of wall time (FR-01) and every ``every`` events.
    ``path=None`` keeps the cursor in memory only (replay mode)."""

    def __init__(
        self,
        path: str | Path | None,
        every: int = CHECKPOINT_EVERY,
        interval_s: float = CHECKPOINT_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.every = max(1, every)
        self.interval_s = interval_s
        self.clock = clock
        self.cursor: int | None = read_cursor(self.path) if self.path is not None else None
        self.events = 0
        self.checkpoints = 0
        self._last_flush = clock()

    def advance(self, time_us: Any) -> None:
        if isinstance(time_us, int):
            self.cursor = time_us
        self.events += 1
        if self.events % self.every == 0 or self.clock() - self._last_flush >= self.interval_s:
            self.flush()

    def flush(self) -> None:
        self._last_flush = self.clock()
        if self.cursor is not None and self.path is not None:
            write_cursor(self.path, self.cursor)
            self.checkpoints += 1

    def resume_cursor(self, overlap_s: float = 0.0) -> int | None:
        """Cursor to reconnect with: the checkpoint minus an overlap, because
        delivery is at-least-once and the downstream store de-duplicates by URI."""
        if self.cursor is None:
            return None
        return max(0, self.cursor - int(overlap_s * 1_000_000))


@dataclass
class GapMonitor:
    """Detects a cursor gap (FR-03): after a resume from cursor C, the first
    event arriving more than ``threshold_s`` after C means the server could not
    replay that interval. Each gap is logged at ERROR and passed to ``on_gap``."""

    threshold_s: float = 60.0
    on_gap: GapHandler | None = None
    expected_from: int | None = None
    gaps: list[tuple[int, int]] = field(default_factory=list)

    def expect(self, cursor: int | None) -> None:
        self.expected_from = cursor

    async def observe(self, time_us: Any) -> None:
        if self.expected_from is None or not isinstance(time_us, int):
            return
        start, self.expected_from = self.expected_from, None
        if time_us - start > self.threshold_s * 1_000_000:
            self.gaps.append((start, time_us))
            log.error(
                "jetstream: cursor gap of %.0f s (%d -> %d); posts in that interval were not received",
                (time_us - start) / 1_000_000,
                start,
                time_us,
            )
            if self.on_gap is not None:
                maybe = self.on_gap(start, time_us)
                if asyncio.iscoroutine(maybe):
                    await maybe


@dataclass
class ConsumeStats:
    events: int = 0
    posts: int = 0
    deletes: int = 0
    skipped: int = 0
    undecodable: int = 0
    errors: int = 0


async def consume(
    messages: AsyncIterable[str | bytes],
    handler: Handler,
    state: CursorState,
    salt: str = "",
    *,
    on_delete: DeleteHandler | None = None,
    gaps: GapMonitor | None = None,
    stats: ConsumeStats | None = None,
) -> int:
    """Feed every frame through the parser and the handlers.
    Returns the number of posts handled; ``stats`` collects the rest."""
    stats = stats if stats is not None else ConsumeStats()
    handled = 0
    async for raw in messages:
        try:
            obj = json.loads(raw)
        except (TypeError, ValueError):
            stats.undecodable += 1
            log.warning("jetstream: skipping undecodable frame")
            continue
        if not isinstance(obj, dict):
            stats.undecodable += 1
            continue
        stats.events += 1
        if gaps is not None:
            await gaps.observe(obj.get("time_us"))
        deleted = parse_delete_event(obj)
        if deleted is not None:
            if on_delete is not None:
                try:
                    await on_delete(deleted)
                    stats.deletes += 1
                except Exception:
                    stats.errors += 1
                    log.exception("jetstream: delete handler failed for %s", deleted)
            state.advance(obj.get("time_us"))
            continue
        post = parse_jetstream_event(obj, salt)
        if post is None:
            stats.skipped += 1
            state.advance(obj.get("time_us"))
            continue
        try:
            await handler(post)
            handled += 1
            stats.posts += 1
        except Exception:
            stats.errors += 1
            log.exception("jetstream: handler failed for %s", post.post_id)
        # Advance only after the handler ran, so a crash mid-post replays it.
        state.advance(obj.get("time_us"))
    return handled


async def _lines(path: Path) -> AsyncIterator[str]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield line
            await asyncio.sleep(0)


async def replay_file(
    path: str | Path,
    handler: Handler,
    salt: str = "",
    *,
    on_delete: DeleteHandler | None = None,
    cursor_path: str | Path | None = None,
) -> ConsumeStats:
    """Replay recorded Jetstream frames (one JSON object per line) through ``consume``.
    Needs no ethics gate: it reads a file, not the network."""
    stats = ConsumeStats()
    state = CursorState(cursor_path)
    await consume(_lines(Path(path)), handler, state, salt, on_delete=on_delete, stats=stats)
    state.flush()
    return stats


async def run_jetstream(
    settings: Settings,
    handler: Handler,
    cursor_path: str | Path | None = None,
    *,
    on_delete: DeleteHandler | None = None,
    on_gap: GapHandler | None = None,
    max_reconnects: int | None = None,
) -> None:
    """Tail Jetstream forever (or until ``max_reconnects`` failures) with exponential backoff.
    Refuses to start unless the live-ingest gate is open (see ``live_ingest_problems``)."""
    require_live_ingest_approved(settings)
    import websockets

    state = CursorState(
        cursor_path or settings.jetstream_cursor_path, interval_s=settings.jetstream_checkpoint_s
    )
    gaps = GapMonitor(threshold_s=settings.jetstream_gap_alert_s, on_gap=on_gap)
    salt = default_salt(settings)
    backoff = 1.0
    failures = 0
    while True:
        resume = state.resume_cursor(settings.jetstream_overlap_s)
        gaps.expect(state.cursor)
        url = build_url(settings.jetstream_url, resume)
        try:
            async with websockets.connect(url, max_size=None) as ws:
                log.info("jetstream: connected to %s", url)
                backoff = 1.0
                await consume(ws, handler, state, salt, on_delete=on_delete, gaps=gaps)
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
    "parse_delete_event",
    "parse_at_uri",
    "run_jetstream",
    "replay_file",
    "consume",
    "ConsumeStats",
    "CursorState",
    "GapMonitor",
    "LiveIngestNotApproved",
    "live_ingest_problems",
    "require_live_ingest_approved",
    "read_cursor",
    "write_cursor",
    "build_url",
    "POST_COLLECTION",
    "CHECKPOINT_EVERY",
    "CHECKPOINT_INTERVAL_S",
]
