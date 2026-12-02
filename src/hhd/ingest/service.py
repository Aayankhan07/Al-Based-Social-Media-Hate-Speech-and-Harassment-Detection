"""Ingest service: the one place where an ingested post meets the pipeline.

Live Jetstream, replay files, the Discord bot and ``POST /v1/ingest`` all go
through ``IngestService.handle`` and ``IngestService.delete``, so the offline
drill exercises the code that will run live. It adds what the pipeline alone
does not do:

- at-least-once delivery: a URI that already has a decision is skipped, so no
  post receives two decision records (FR-01);
- author deletions: the text is removed everywhere and a hashed tombstone stops
  a replayed create from re-ingesting it (ethics section 2);
- thread context: the parent post's text is looked up in the store and passed
  to the reasoner, so threads are reconstructed without API calls (FR-02);
- score once: identical normalised text within the dedupe window reuses the
  fast-tier score and the reasoner output (FR-07), while the aggregator still
  sees every copy, because copy-paste pile-ons are a harassment pattern.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from hhd.normalise.text import dedupe_key
from hhd.schemas import ModerationResult, PostRecord, ReasonerOutput, ScoreRecord

log = logging.getLogger(__name__)


class _TTLCache:
    def __init__(self, ttl_s: float, max_items: int = 50_000) -> None:
        self.ttl_s = ttl_s
        self.max_items = max_items
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        item = self._data.get(key)
        if item is None or time.monotonic() - item[0] > self.ttl_s:
            self._data.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return item[1]

    def put(self, key: str, value: Any) -> None:
        self._data[key] = (time.monotonic(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)


class CachingScorer:
    """Wraps a scorer so identical normalised text is scored once per window."""

    def __init__(self, inner: Any, ttl_s: float) -> None:
        self.inner = inner
        self.cache = _TTLCache(ttl_s)

    @property
    def model_version(self) -> str:
        return self.inner.model_version

    def score_texts(self, texts: list[str]) -> list[ScoreRecord]:
        out: list[ScoreRecord | None] = [self.cache.get(dedupe_key(t)) for t in texts]
        missing = [i for i, s in enumerate(out) if s is None]
        if missing:
            fresh = self.inner.score_texts([texts[i] for i in missing])
            for i, rec in zip(missing, fresh, strict=True):
                self.cache.put(dedupe_key(texts[i]), rec)
                out[i] = rec
        return [s for s in out if s is not None]


class CachingReasoner:
    """Wraps a reasoner so the same text with the same parent is judged once per window."""

    def __init__(self, inner: Any, ttl_s: float) -> None:
        self.inner = inner
        self.cache = _TTLCache(ttl_s)

    def judge(
        self,
        post: PostRecord,
        score: ScoreRecord,
        parent_text: str | None = None,
        thread_summary: str | None = None,
    ) -> ReasonerOutput:
        key = dedupe_key(post.text) + "|" + dedupe_key(parent_text or "") + "|" + dedupe_key(thread_summary or "")
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        out = self.inner.judge(post, score, parent_text=parent_text, thread_summary=thread_summary)
        self.cache.put(key, out)
        return out


@dataclass
class IngestOutcome:
    status: str  # processed | duplicate_uri | tombstoned
    post_id: str
    result: ModerationResult | None = None
    duplicate_of: str | None = None
    had_parent_context: bool = False


@dataclass
class IngestCounters:
    processed: int = 0
    duplicate_uri: int = 0
    duplicate_text: int = 0
    tombstoned: int = 0
    deleted: int = 0
    with_parent_context: int = 0
    by_band: dict[str, int] = field(default_factory=dict)
    by_action: dict[str, int] = field(default_factory=dict)


class IngestService:
    def __init__(self, pipeline: Any, repo: Any, dedupe_window_hours: int = 24) -> None:
        self.pipeline = pipeline
        self.repo = repo
        self.window = timedelta(hours=dedupe_window_hours)
        ttl = self.window.total_seconds()
        if not isinstance(pipeline.scorer, CachingScorer):
            pipeline.scorer = CachingScorer(pipeline.scorer, ttl)
        if not isinstance(pipeline.reasoner, CachingReasoner):
            pipeline.reasoner = CachingReasoner(pipeline.reasoner, ttl)
        self.counters = IngestCounters()

    # -- posts ---------------------------------------------------------------

    def handle(self, post: PostRecord) -> IngestOutcome:
        existing = self.repo.get_result(post.post_id)
        if existing is not None:
            self.counters.duplicate_uri += 1
            return IngestOutcome("duplicate_uri", post.post_id, existing)
        is_tombstoned = getattr(self.repo, "is_tombstoned", None)
        if callable(is_tombstoned) and is_tombstoned(post.post_id):
            self.counters.tombstoned += 1
            return IngestOutcome("tombstoned", post.post_id)

        parent_text: str | None = None
        get_post = getattr(self.repo, "get_post", None)
        if post.reply_parent and callable(get_post):
            parent = get_post(post.reply_parent)
            parent_text = parent.text if parent is not None else None

        key = dedupe_key(post.text)
        first: str | None = None
        lookup = getattr(self.repo, "dedupe_lookup", None)
        if callable(lookup):
            first = lookup(key, post.created_at - self.window)

        result = self.pipeline.process(post, parent_text=parent_text)

        if first is None:
            record = getattr(self.repo, "dedupe_record", None)
            if callable(record):
                record(key, post.post_id, post.created_at)
        else:
            self.counters.duplicate_text += 1
        c = self.counters
        c.processed += 1
        c.with_parent_context += int(parent_text is not None)
        c.by_band[result.router.band] = c.by_band.get(result.router.band, 0) + 1
        act = result.system_decision.action
        c.by_action[act] = c.by_action.get(act, 0) + 1
        return IngestOutcome("processed", post.post_id, result, duplicate_of=first, had_parent_context=parent_text is not None)

    def delete(self, uri: str) -> dict[str, int]:
        """Apply a Jetstream delete commit (or a user deletion request)."""
        self.counters.deleted += 1
        delete_post = getattr(self.repo, "delete_post", None)
        if not callable(delete_post):
            return {}
        counts = delete_post(uri)
        log.info("ingest: honoured deletion (%s)", ", ".join(f"{k}={v}" for k, v in counts.items() if v))
        return counts

    def record_gap(self, start_us: int, end_us: int, source: str = "jetstream") -> None:
        record = getattr(self.repo, "record_gap", None)
        if callable(record):
            record(source, start_us, end_us)

    # -- async adapters for the consumers --------------------------------------

    async def ahandle(self, post: PostRecord) -> IngestOutcome:
        return await asyncio.to_thread(self.handle, post)

    async def adelete(self, uri: str) -> dict[str, int]:
        return await asyncio.to_thread(self.delete, uri)

    async def agap(self, start_us: int, end_us: int) -> None:
        await asyncio.to_thread(self.record_gap, start_us, end_us)


__all__ = ["IngestService", "IngestOutcome", "IngestCounters", "CachingScorer", "CachingReasoner"]
