"""Harassment aggregator (stage 6): pile-on and repeat-targeting signals over flagged events.

Pure in-memory; time is always injected (`ts` / `now`) so it is deterministic in
tests. `load_from_rows` rebuilds the store from `flagged_events` rows in storage.

The rules are the primary signal. When ``Settings.harassment_model_enabled`` is set and the
gradient-boosted model file exists (``hhd.aggregate.model``), ``model_score`` rates the
flagged replies aimed at a target and ``evaluate`` adds a watch-level ``pile_on`` signal for
a target the rules do not flag but the model scores at or above its threshold. The model never
raises an alert, so it never changes a decision (FR-24); a missing model means rules only.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from hhd.aggregate.features import ThreadEvent, thread_features
from hhd.aggregate.model import HarassmentModel, load_model
from hhd.config import Settings
from hhd.schemas import AggregatorSignal, PostRecord, SignalName


def _as_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


@dataclass(frozen=True)
class FlaggedEvent:
    author_id: str
    target_id: str
    post_id: str
    ts: datetime


class HarassmentAggregator:
    """Keeps flagged events `(author_id, target_id, post_id, ts)` and derives signals per target."""

    def __init__(self, settings: Settings, model: HarassmentModel | None = None):
        self.settings = settings
        self._events: dict[str, FlaggedEvent] = {}  # keyed by post_id (idempotent)
        self._by_target: dict[str, list[FlaggedEvent]] = defaultdict(list)
        self._adds_since_prune = 0
        if model is None and getattr(settings, "harassment_model_enabled", False):
            model = load_model(settings.harassment_model_path)
        self.model = model

    @property
    def events(self) -> list[FlaggedEvent]:
        return list(self._events.values())

    def add_event(self, author_id: str, target_id: str, post_id: str, ts: datetime) -> None:
        if post_id in self._events:
            return
        ev = FlaggedEvent(author_id=author_id, target_id=target_id, post_id=post_id, ts=_as_utc(ts))
        self._events[post_id] = ev
        self._by_target[target_id].append(ev)

    def load_from_rows(self, rows: Iterable[Mapping[str, Any] | tuple[Any, ...]]) -> int:
        """Rebuild from storage rows: mappings with `author_id, target_id, post_id, ts` or 4-tuples."""
        n = 0
        for row in rows:
            if isinstance(row, Mapping):
                author_id, target_id, post_id, ts = row["author_id"], row["target_id"], row["post_id"], row["ts"]
            else:
                author_id, target_id, post_id, ts = row[0], row[1], row[2], row[3]
            before = len(self._events)
            self.add_event(str(author_id), str(target_id), str(post_id), ts)
            n += len(self._events) - before
        return n

    def prune(self, before: datetime) -> int:
        cutoff = _as_utc(before)
        stale = [pid for pid, ev in self._events.items() if ev.ts < cutoff]
        if not stale:
            return 0
        stale_ids = set(stale)
        touched: set[str] = set()
        for pid in stale:
            touched.add(self._events.pop(pid).target_id)
        for target in touched:
            kept = [e for e in self._by_target[target] if e.post_id not in stale_ids]
            if kept:
                self._by_target[target] = kept
            else:
                del self._by_target[target]
        return len(stale)

    PRUNE_EVERY = 1000

    def add_flagged(self, post: PostRecord, target_id: str, ts: datetime) -> list[AggregatorSignal]:
        self.add_event(post.author_id, target_id, post.post_id, ts)
        self._adds_since_prune += 1
        if self._adds_since_prune >= self.PRUNE_EVERY:
            # Bound memory: drop events older than the longest window any signal looks at.
            self.prune(_as_utc(ts) - self._max_window())
            self._adds_since_prune = 0
        return self.evaluate(target_id, ts)

    def _max_window(self) -> timedelta:
        return max(
            timedelta(hours=self.settings.pile_on_window_hours),
            timedelta(days=self.settings.repeat_window_days),
        )

    def evaluate(self, target_id: str, now: datetime) -> list[AggregatorSignal]:
        now = _as_utc(now)
        events = self._by_target.get(target_id, [])
        signals: list[AggregatorSignal] = []
        pile = self._pile_on(target_id, events, now)
        if pile is not None:
            signals.append(pile)
        signals.extend(self._repeat_targeting(target_id, events, now))
        if pile is None and self.model is not None:
            watch = self._model_watch(target_id, events, now)
            if watch is not None:
                signals.append(watch)
        return signals

    def target_features(self, target_id: str, now: datetime) -> dict[str, float]:
        """Thread features over the flagged replies aimed at ``target_id`` in the longest window.

        Per-post scores are not kept with flagged events, so the risk features are missing
        (NaN) and every event counts as flagged."""
        now = _as_utc(now)
        start = now - self._max_window()
        evs = [e for e in self._by_target.get(target_id, []) if start <= e.ts <= now]
        return thread_features(
            [ThreadEvent(post_id=e.post_id, author_id=e.author_id, ts=e.ts.timestamp(), target_id=target_id) for e in evs],
            pile_on_window_s=self.settings.pile_on_window_hours * 3600.0,
            repeat_window_s=self.settings.repeat_window_days * 86400.0,
        )

    def model_score(self, target_id: str, now: datetime) -> float | None:
        """Model probability that replies to ``target_id`` amount to harassment; None without a model."""
        if self.model is None or not self._by_target.get(target_id):
            return None
        try:
            return self.model.score_features(self.target_features(target_id, now))
        except Exception:  # noqa: BLE001 - the model is advisory; rules keep working
            return None

    def _model_watch(self, target_id: str, events: list[FlaggedEvent], now: datetime) -> AggregatorSignal | None:
        score = self.model_score(target_id, now)
        if score is None or self.model is None:
            return None
        threshold = self.settings.harassment_model_threshold
        if score < (self.model.threshold if threshold is None else threshold):
            return None
        start = now - timedelta(hours=self.settings.pile_on_window_hours)
        window = [e for e in events if start <= e.ts <= now]
        if not window:
            return None
        authors = sorted({e.author_id for e in window})
        return AggregatorSignal(
            signal=SignalName.pile_on,
            target_id=target_id,
            author_ids=authors,
            post_ids=sorted({e.post_id for e in window}),
            count=len(authors),
            window_start=start,
            window_end=now,
            level="watch",
        )

    @staticmethod
    def _level(count: int, alert_at: int, watch_at: int) -> str | None:
        if count >= alert_at:
            return "alert"
        if count >= watch_at:
            return "watch"
        return None

    def _pile_on(self, target_id: str, events: list[FlaggedEvent], now: datetime) -> AggregatorSignal | None:
        start = now - timedelta(hours=self.settings.pile_on_window_hours)
        window = [e for e in events if start <= e.ts <= now]
        authors = sorted({e.author_id for e in window})
        level = self._level(len(authors), self.settings.pile_on_min_authors, self.settings.pile_on_watch_authors)
        if level is None:
            return None
        return AggregatorSignal(
            signal=SignalName.pile_on,
            target_id=target_id,
            author_ids=authors,
            post_ids=sorted({e.post_id for e in window}),
            count=len(authors),
            window_start=start,
            window_end=now,
            level=level,  # type: ignore[arg-type]
        )

    def _repeat_targeting(
        self, target_id: str, events: list[FlaggedEvent], now: datetime
    ) -> list[AggregatorSignal]:
        start = now - timedelta(days=self.settings.repeat_window_days)
        per_author: dict[str, list[FlaggedEvent]] = defaultdict(list)
        for e in events:
            if start <= e.ts <= now:
                per_author[e.author_id].append(e)
        signals: list[AggregatorSignal] = []
        for author_id in sorted(per_author):
            evs = per_author[author_id]
            days: set[date] = {e.ts.date() for e in evs}
            level = self._level(len(days), self.settings.repeat_min_days, self.settings.repeat_watch_days)
            if level is None:
                continue
            signals.append(
                AggregatorSignal(
                    signal=SignalName.repeat_targeting,
                    target_id=target_id,
                    author_ids=[author_id],
                    post_ids=sorted({e.post_id for e in evs}),
                    count=len(days),
                    window_start=start,
                    window_end=now,
                    level=level,  # type: ignore[arg-type]
                )
            )
        return signals


__all__ = ["HarassmentAggregator", "FlaggedEvent"]
