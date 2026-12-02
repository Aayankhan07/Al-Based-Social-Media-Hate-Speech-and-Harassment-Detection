"""Tests for the harassment aggregator: pile-on and repeat-targeting signals."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from hhd.aggregate.aggregator import HarassmentAggregator
from hhd.config import Settings
from hhd.schemas import PostRecord, SignalName

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        pile_on_window_hours=24,
        pile_on_min_authors=5,
        pile_on_watch_authors=3,
        repeat_window_days=30,
        repeat_min_days=3,
        repeat_watch_days=2,
    )


@pytest.fixture
def agg(settings: Settings) -> HarassmentAggregator:
    return HarassmentAggregator(settings)


def post(author: str, pid: str, target: str = "victim") -> PostRecord:
    return PostRecord(post_id=pid, platform="bluesky", author_id=author, text="[insult]", parent_author_id=target)


def by_name(signals: list, name: SignalName) -> list:
    return [s for s in signals if s.signal == name]


# ---------------------------------------------------------------------------
# pile_on
# ---------------------------------------------------------------------------


def test_no_signal_below_watch(agg: HarassmentAggregator) -> None:
    assert agg.add_flagged(post("a1", "p1"), "victim", T0) == []
    assert agg.add_flagged(post("a2", "p2"), "victim", T0 + timedelta(minutes=1)) == []


def test_pile_on_watch_then_alert(agg: HarassmentAggregator) -> None:
    for i in range(1, 3):
        agg.add_flagged(post(f"a{i}", f"p{i}"), "victim", T0 + timedelta(minutes=i))
    sig = by_name(agg.add_flagged(post("a3", "p3"), "victim", T0 + timedelta(minutes=3)), SignalName.pile_on)
    assert len(sig) == 1 and sig[0].level == "watch" and sig[0].count == 3
    assert sorted(sig[0].author_ids) == ["a1", "a2", "a3"]
    assert sorted(sig[0].post_ids) == ["p1", "p2", "p3"]
    assert sig[0].target_id == "victim"

    agg.add_flagged(post("a4", "p4"), "victim", T0 + timedelta(minutes=4))
    sig = by_name(agg.add_flagged(post("a5", "p5"), "victim", T0 + timedelta(minutes=5)), SignalName.pile_on)
    assert len(sig) == 1 and sig[0].level == "alert" and sig[0].count == 5
    assert sig[0].window_end == T0 + timedelta(minutes=5)
    assert sig[0].window_start == sig[0].window_end - timedelta(hours=24)


def test_pile_on_counts_distinct_authors(agg: HarassmentAggregator) -> None:
    for i in range(6):
        signals = agg.add_flagged(post("same", f"p{i}"), "victim", T0 + timedelta(minutes=i))
    assert by_name(signals, SignalName.pile_on) == []


def test_pile_on_window_expires(agg: HarassmentAggregator) -> None:
    for i in range(1, 5):
        agg.add_flagged(post(f"a{i}", f"p{i}"), "victim", T0 + timedelta(minutes=i))
    # five distinct authors but the first four are now outside the 24 hour window
    later = T0 + timedelta(hours=25)
    signals = agg.add_flagged(post("a5", "p5"), "victim", later)
    assert by_name(signals, SignalName.pile_on) == []
    # evaluate with an injected now inside the window still sees them
    sig = by_name(agg.evaluate("victim", T0 + timedelta(minutes=10)), SignalName.pile_on)
    assert sig and sig[0].level == "watch" and sig[0].count == 4


def test_pile_on_is_per_target(agg: HarassmentAggregator) -> None:
    for i in range(5):
        agg.add_flagged(post(f"a{i}", f"p{i}"), "other_target", T0)
    assert agg.evaluate("victim", T0) == []
    assert by_name(agg.evaluate("other_target", T0), SignalName.pile_on)[0].level == "alert"


# ---------------------------------------------------------------------------
# repeat_targeting
# ---------------------------------------------------------------------------


def test_repeat_targeting_watch_then_alert(agg: HarassmentAggregator) -> None:
    agg.add_flagged(post("stalker", "p1"), "victim", T0)
    assert by_name(agg.evaluate("victim", T0), SignalName.repeat_targeting) == []
    # same day again: still one distinct day
    agg.add_flagged(post("stalker", "p2"), "victim", T0 + timedelta(hours=2))
    assert by_name(agg.evaluate("victim", T0 + timedelta(hours=2)), SignalName.repeat_targeting) == []

    sig = by_name(agg.add_flagged(post("stalker", "p3"), "victim", T0 + timedelta(days=1)), SignalName.repeat_targeting)
    assert len(sig) == 1 and sig[0].level == "watch" and sig[0].count == 2
    assert sig[0].author_ids == ["stalker"]

    sig = by_name(agg.add_flagged(post("stalker", "p4"), "victim", T0 + timedelta(days=2)), SignalName.repeat_targeting)
    assert len(sig) == 1 and sig[0].level == "alert" and sig[0].count == 3
    assert sorted(sig[0].post_ids) == ["p1", "p2", "p3", "p4"]
    assert sig[0].window_end == T0 + timedelta(days=2)
    assert sig[0].window_start == sig[0].window_end - timedelta(days=30)


def test_repeat_targeting_window_expires(agg: HarassmentAggregator) -> None:
    agg.add_flagged(post("stalker", "p1"), "victim", T0)
    agg.add_flagged(post("stalker", "p2"), "victim", T0 + timedelta(days=1))
    agg.add_flagged(post("stalker", "p3"), "victim", T0 + timedelta(days=2))
    assert by_name(agg.evaluate("victim", T0 + timedelta(days=2)), SignalName.repeat_targeting)[0].level == "alert"
    # 31 days later only the last day remains inside the window: no signal
    assert by_name(agg.evaluate("victim", T0 + timedelta(days=31, hours=1)), SignalName.repeat_targeting) == []


def test_repeat_targeting_is_per_author(agg: HarassmentAggregator) -> None:
    agg.add_flagged(post("a1", "p1"), "victim", T0)
    agg.add_flagged(post("a2", "p2"), "victim", T0 + timedelta(days=1))
    agg.add_flagged(post("a3", "p3"), "victim", T0 + timedelta(days=2))
    assert by_name(agg.evaluate("victim", T0 + timedelta(days=2)), SignalName.repeat_targeting) == []


def test_both_signals_can_fire_together(agg: HarassmentAggregator) -> None:
    for i in range(3):
        agg.add_flagged(post("stalker", f"s{i}"), "victim", T0 + timedelta(days=i))
    for i in range(4):
        agg.add_flagged(post(f"a{i}", f"p{i}"), "victim", T0 + timedelta(days=2, minutes=i))
    signals = agg.evaluate("victim", T0 + timedelta(days=2, minutes=5))
    assert {s.signal for s in signals} == {SignalName.pile_on, SignalName.repeat_targeting}
    assert by_name(signals, SignalName.pile_on)[0].level == "alert"  # stalker + a0..a3 = 5 authors


# ---------------------------------------------------------------------------
# rebuild from storage, timezone handling
# ---------------------------------------------------------------------------


def test_load_from_rows(settings: Settings) -> None:
    rows = [
        {"author_id": f"a{i}", "target_id": "victim", "post_id": f"p{i}", "ts": T0 + timedelta(minutes=i)}
        for i in range(5)
    ]
    agg = HarassmentAggregator(settings)
    agg.load_from_rows(rows)
    sig = by_name(agg.evaluate("victim", T0 + timedelta(minutes=10)), SignalName.pile_on)
    assert sig and sig[0].level == "alert" and sig[0].count == 5


def test_load_from_rows_accepts_tuples_and_naive_datetimes(settings: Settings) -> None:
    naive = T0.replace(tzinfo=None)
    rows = [(f"a{i}", "victim", f"p{i}", naive + timedelta(minutes=i)) for i in range(3)]
    agg = HarassmentAggregator(settings)
    agg.load_from_rows(rows)
    sig = by_name(agg.evaluate("victim", T0 + timedelta(minutes=10)), SignalName.pile_on)
    assert sig and sig[0].level == "watch"


def test_load_from_rows_dedupes_post_ids(settings: Settings) -> None:
    rows = [{"author_id": "a1", "target_id": "victim", "post_id": "p1", "ts": T0}] * 3
    agg = HarassmentAggregator(settings)
    agg.load_from_rows(rows)
    assert len(agg.events) == 1
