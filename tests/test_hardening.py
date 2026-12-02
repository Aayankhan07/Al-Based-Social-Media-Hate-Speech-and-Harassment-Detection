"""Tests for operational guards: aggregator pruning, API bind guard, repo-root detection."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hhd import cli, config
from hhd.aggregate.aggregator import HarassmentAggregator
from hhd.config import Settings
from hhd.schemas import PostRecord

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _post(author: str, pid: str) -> PostRecord:
    return PostRecord(post_id=pid, platform="bluesky", author_id=author, text="x", parent_author_id="victim")


def test_aggregator_prunes_events_outside_every_window(monkeypatch: pytest.MonkeyPatch) -> None:
    agg = HarassmentAggregator(Settings(_env_file=None, repeat_window_days=30, pile_on_window_hours=24))
    monkeypatch.setattr(HarassmentAggregator, "PRUNE_EVERY", 3)
    agg.add_flagged(_post("a", "old"), "victim", T0)
    agg.add_flagged(_post("b", "new1"), "victim", T0 + timedelta(days=40))
    agg.add_flagged(_post("c", "new2"), "victim", T0 + timedelta(days=40))  # third add triggers prune
    assert {e.post_id for e in agg.events} == {"new1", "new2"}


def test_aggregator_prune_drops_empty_targets() -> None:
    agg = HarassmentAggregator(Settings(_env_file=None))
    agg.add_event("a", "t1", "p1", T0)
    assert agg.prune(T0 + timedelta(seconds=1)) == 1
    assert agg.events == [] and "t1" not in agg._by_target


def _api_args(host: str) -> argparse.Namespace:
    return argparse.Namespace(host=host, port=8000, reload=False)


def test_api_refuses_public_bind_with_default_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HHD_API_TOKEN", "dev-token")
    ran: list[str] = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: ran.append("run"))
    assert cli._cmd_api(_api_args("0.0.0.0")) == 2
    assert ran == []


@pytest.mark.parametrize(
    ("host", "token"), [("127.0.0.1", "dev-token"), ("0.0.0.0", "a-long-random-production-token")]
)
def test_api_starts_on_loopback_or_with_real_token(monkeypatch: pytest.MonkeyPatch, host: str, token: str) -> None:
    monkeypatch.setenv("HHD_API_TOKEN", token)
    ran: list[str] = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: ran.append(k["host"]))
    assert cli._cmd_api(_api_args(host)) == 0
    assert ran == [host]


def test_repo_root_prefers_hhd_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HHD_HOME", str(tmp_path))
    assert config._find_repo_root() == tmp_path.resolve()


def test_repo_root_is_checkout_in_source_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HHD_HOME", raising=False)
    root = config._find_repo_root()
    assert (root / "policy" / "policy.md").exists()
