"""Phase 4 queue work: triage order, signal filter, harassment score, thread view, and the
reviewer wellbeing session (NFR-12). No network."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from hhd.api import deps
from hhd.api.app import create_app
from hhd.config import Settings
from hhd.schemas import (
    AggregatorSignal,
    Decision,
    ModerationResult,
    PostRecord,
    ReviewDecision,
    RouterDecision,
    SignalName,
)
from hhd.storage.db import ensure_result_columns, init_db
from hhd.storage.repo import Repo
from hhd.testing import FakeScorer

TOKEN = "q-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
T0 = datetime(2027, 4, 5, 9, 0, tzinfo=UTC)
ROOT = "at://did:plc:t/app.bsky.feed.post/root"


def sig(kind: str, level: str, authors: int) -> AggregatorSignal:
    return AggregatorSignal(
        signal=SignalName(kind),
        target_id="target",
        author_ids=[f"a{i}" for i in range(authors)],
        post_ids=["x"],
        count=authors,
        window_start=T0,
        window_end=T0,
        level=level,  # type: ignore[arg-type]
    )


def make(
    pid: str,
    severity: int,
    risk: float = 0.5,
    minutes: int = 0,
    signals: list[AggregatorSignal] | None = None,
    reply_root: str | None = None,
) -> ModerationResult:
    post = PostRecord(
        post_id=pid, platform="bluesky", author_id="author", text=f"[insult] {pid}", uri=pid,
        reply_root=reply_root, reply_parent=reply_root, parent_author_id="target" if reply_root else None,
        created_at=T0 + timedelta(minutes=minutes),
    )
    return ModerationResult(
        post=post,
        score=FakeScorer().score_texts([post.text])[0],
        router=RouterDecision(post_id=pid, band="escalate", score=risk, threshold_low=0.3, threshold_high=0.92),
        signals=signals or [],
        system_decision=Decision(action="warn", category="harassment", severity=severity, policy_clause="R1"),
        needs_review=True,
        created_at=T0 + timedelta(minutes=minutes),
    )


@pytest.fixture
def repo() -> Repo:
    return Repo(init_db("sqlite://"))


@pytest.fixture
def seeded(repo: Repo) -> Repo:
    items = [
        make("low-old", 2, risk=0.9, minutes=0),
        make("sev3", 3, risk=0.1, minutes=50),
        make("watch-big", 2, risk=0.4, minutes=10, signals=[sig("pile_on", "watch", 9)]),
        make("alert-small", 2, risk=0.3, minutes=20, signals=[sig("repeat_targeting", "alert", 2)]),
        make("alert-big", 2, risk=0.2, minutes=30, signals=[sig("pile_on", "alert", 6)], reply_root=ROOT),
        make("low-new", 2, risk=0.9, minutes=40),
    ]
    for r in items:
        repo.save_result(r)
    return repo


def ids(results: list[ModerationResult]) -> list[str]:
    return [r.post.post_id for r in results]


def test_triage_order(seeded: Repo) -> None:
    # severity, then alert flag, then distinct authors, then risk, then oldest first
    assert ids(seeded.queue()) == ["sev3", "alert-big", "alert-small", "watch-big", "low-old", "low-new"]
    assert ids(seeded.queue(order="recent")) == ["sev3", "low-new", "alert-big", "alert-small", "watch-big", "low-old"]


def test_signal_filter_and_count(seeded: Repo) -> None:
    assert ids(seeded.queue(signal="pile_on")) == ["alert-big", "watch-big"]
    assert ids(seeded.queue(signal="repeat_targeting")) == ["alert-small"]
    assert seeded.queue_count() == 6 and seeded.queue_count(signal="pile_on") == 2
    seeded.save_review(ReviewDecision(post_id="alert-big", reviewer_id="m_01", decision=Decision()))
    assert seeded.queue_count(signal="pile_on") == 1


def test_migration_adds_and_backfills_columns(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    payload = make("p1", 2, risk=0.77, signals=[sig("pile_on", "alert", 5)], reply_root=ROOT).model_dump(mode="json")
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE results (post_id VARCHAR(128) PRIMARY KEY, band VARCHAR(16), action VARCHAR(16), "
        "category VARCHAR(16), severity INTEGER, needs_review BOOLEAN, created_at DATETIME, payload JSON)"
    )
    con.execute(
        "INSERT INTO results VALUES (?, 'escalate', 'warn', 'harassment', 2, 1, ?, ?)",
        ("p1", T0.isoformat(), json.dumps(payload)),
    )
    con.commit()
    con.close()
    engine = init_db(f"sqlite:///{db.as_posix()}")
    row = sqlite3.connect(db).execute(
        "SELECT has_signal_alert, signal_authors, signal_kinds, risk, thread_root FROM results"
    ).fetchone()
    assert row == (1, 5, ",pile_on,", 0.77, ROOT)
    assert ensure_result_columns(engine) == []  # idempotent
    assert ids(Repo(engine).queue(signal="pile_on")) == ["p1"]


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


class FakeAggregator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def model_score(self, target_id: str, now: datetime) -> float:
        self.calls.append(target_id)
        return 0.42


def _client(repo: Repo, settings: Settings, aggregator: Any | None) -> TestClient:
    deps.reset_state()
    app = create_app()
    app.dependency_overrides[deps.get_settings] = lambda: settings
    app.dependency_overrides[deps.get_repo] = lambda: repo
    app.dependency_overrides[deps.get_harassment_aggregator] = lambda: aggregator
    return TestClient(app)


@pytest.fixture
def client(seeded: Repo) -> Iterator[TestClient]:
    with _client(seeded, Settings(_env_file=None, api_token=TOKEN), None) as c:
        yield c
    deps.reset_state()


def test_api_queue_order_filter_and_fields(client: TestClient) -> None:
    r = client.get("/v1/queue", headers=AUTH)
    body = r.json()
    assert [i["post"]["post_id"] for i in body][:2] == ["sev3", "alert-big"]
    assert r.headers["x-total-count"] == "6"
    top = body[1]
    assert top["has_signal_alert"] is True and top["signal_authors"] == 6
    assert top["thread_root"] == ROOT and top["harassment_score"] is None
    assert body[0]["thread_root"] == "sev3"  # a top-level post is its own root
    recent = client.get("/v1/queue", params={"order": "recent"}, headers=AUTH).json()
    assert recent[1]["post"]["post_id"] == "low-new"
    only = client.get("/v1/queue", params={"signal": "repeat_targeting"}, headers=AUTH)
    assert [i["post"]["post_id"] for i in only.json()] == ["alert-small"] and only.headers["x-total-count"] == "1"
    assert client.get("/v1/queue", params={"signal": "bogus"}, headers=AUTH).status_code == 422
    assert client.get("/v1/queue", params={"order": "bogus"}, headers=AUTH).status_code == 422


def test_api_harassment_score_when_model_enabled(seeded: Repo) -> None:
    agg = FakeAggregator()
    settings = Settings(_env_file=None, api_token=TOKEN, harassment_model_enabled=True)
    with _client(seeded, settings, agg) as c:
        body = c.get("/v1/queue", headers=AUTH).json()
    deps.reset_state()
    by_id = {i["post"]["post_id"]: i for i in body}
    assert by_id["alert-big"]["harassment_score"] == 0.42  # reply with a target
    assert by_id["sev3"]["harassment_score"] is None  # top-level post: no target
    assert agg.calls == ["target"]


def test_harassment_dependency_off_by_default() -> None:
    assert deps.get_harassment_aggregator(Settings(_env_file=None)) is None


def test_api_thread_view(seeded: Repo, client: TestClient) -> None:
    seeded.save_result(make(ROOT, 0, minutes=-5))
    seeded.save_result(make(ROOT + "/x", 2, minutes=35, reply_root=ROOT))
    view = client.get(f"/v1/results/{quote('alert-big', safe='')}/thread", headers=AUTH).json()
    assert view["root"] == ROOT
    assert [e["post"]["post_id"] for e in view["items"]] == [ROOT, "alert-big", ROOT + "/x"]
    assert [e["is_selected"] for e in view["items"]] == [False, True, False]
    assert view["items"][1]["system_decision"]["policy_clause"] == "R1"
    alone = client.get("/v1/results/sev3/thread", headers=AUTH).json()
    assert [e["post"]["post_id"] for e in alone["items"]] == ["sev3"]
    assert client.get("/v1/results/nope/thread", headers=AUTH).status_code == 404
    assert client.get(f"/v1/results/{quote(ROOT, safe='')}", headers=AUTH).status_code == 200


# ---------------------------------------------------------------------------
# Wellbeing session (NFR-12)
# ---------------------------------------------------------------------------


def test_session_counts_minutes_and_breaks(repo: Repo) -> None:
    repo.record_activity("m_01", "start", T0)
    for i in range(10):
        repo.record_activity("m_01", "review", T0 + timedelta(minutes=2 * i))
    s = repo.reviewer_session("m_01", now=T0 + timedelta(minutes=20))
    assert s["active"] and s["items_reviewed"] == 10 and s["minutes"] == 20.0
    assert s["cap_reached"] is False and s["sessions_today"] == 1
    # a 15-minute gap is a break: the session is over
    after = repo.reviewer_session("m_01", now=T0 + timedelta(minutes=18 + 15))
    assert after["active"] is False and after["items_reviewed"] == 0
    assert repo.reviewer_session("m_02", now=T0)["items_reviewed"] == 0


def test_session_caps(repo: Repo) -> None:
    for i in range(150):
        repo.record_activity("m_01", "review", T0 + timedelta(seconds=10 * i))
    s = repo.reviewer_session("m_01", now=T0 + timedelta(seconds=1500))
    assert s["cap_reached"] and s["reasons"] == ["item_cap"]
    assert 0 < s["break_remaining_minutes"] <= 15
    repo.record_activity("m_02", "start", T0)
    repo.record_activity("m_02", "review", T0 + timedelta(minutes=10))
    for k in range(4):
        repo.record_activity("m_02", "review", T0 + timedelta(minutes=20 + 10 * k))
    long = repo.reviewer_session("m_02", now=T0 + timedelta(minutes=46))
    assert long["reasons"] == ["minute_cap"]
    # two sessions already today and no active one: daily cap
    later = T0 + timedelta(hours=3)
    repo.record_activity("m_02", "review", later)
    day = repo.reviewer_session("m_02", now=later + timedelta(minutes=30))
    assert day["sessions_today"] == 2 and day["reasons"] == ["daily_session_cap"]


def test_session_api_start_review_and_cap(seeded: Repo, client: TestClient) -> None:
    started = client.post("/v1/reviewers/m_09/session", headers=AUTH).json()
    assert started["active"] and started["items_reviewed"] == 0 and started["minute_cap"] == 45
    review = {"post_id": "sev3", "reviewer_id": "m_09", "decision": {"action": "none"}}
    assert client.post("/v1/reviews", json=review, headers=AUTH).status_code == 201
    s = client.get("/v1/reviewers/m_09/session", headers=AUTH).json()
    assert s["items_reviewed"] == 1 and s["item_cap"] == 150
    # at the cap a start call does not record activity (the break clock keeps running)
    now = datetime.now(UTC)
    for i in range(150):
        seeded.record_activity("m_10", "review", now - timedelta(seconds=150 - i))
    capped = client.get("/v1/reviewers/m_10/session", headers=AUTH).json()
    assert capped["cap_reached"]
    again = client.post("/v1/reviewers/m_10/session", headers=AUTH).json()
    assert again["items_reviewed"] == capped["items_reviewed"]
    assert again["last_activity_at"] == capped["last_activity_at"]


# ---------------------------------------------------------------------------
# Interleaved order (ethics section 10)
# ---------------------------------------------------------------------------


def test_interleave_helper() -> None:
    from hhd.storage.repo import interleave

    assert interleave([1, 2, 3, 4, 5], ["a", "b"]) == [1, 2, "a", 3, 4, "b", 5]
    assert interleave([1], ["a", "b", "c"]) == [1, "a", "b", "c"]
    assert interleave([], ["a"]) == ["a"] and interleave([1, 2], []) == [1, 2]


def test_interleaved_queue_and_stable_pages(seeded: Repo) -> None:
    # low group: severity < 2 and no alert; a severity-1 item with an alert stays high
    seeded.save_result(make("low-a", 1, risk=0.8, minutes=1))
    seeded.save_result(make("low-b", 1, risk=0.7, minutes=2))
    seeded.save_result(make("low-c", 0, risk=0.9, minutes=3))
    seeded.save_result(make("sev1-alert", 1, risk=0.1, minutes=4, signals=[sig("pile_on", "alert", 5)]))
    triage = ids(seeded.queue(limit=100))
    high = [p for p in triage if p not in {"low-a", "low-b", "low-c"}]
    assert high[:6] == ["sev3", "alert-big", "alert-small", "watch-big", "low-old", "low-new"]
    full = ids(seeded.queue(limit=100, order="interleaved"))
    assert full == [
        "sev3", "alert-big", "low-a",
        "alert-small", "watch-big", "low-b",
        "low-old", "low-new", "low-c",
        "sev1-alert",
    ]
    pages = [ids(seeded.queue(limit=4, offset=o, order="interleaved")) for o in (0, 4, 8, 12)]
    assert sum(pages, []) == full and pages[-1] == []
    assert ids(seeded.queue(order="interleaved", signal="pile_on")) == ["alert-big", "watch-big", "sev1-alert"]


def test_api_interleaved_order(seeded: Repo, client: TestClient) -> None:
    seeded.save_result(make("low-a", 1, minutes=1))
    body = client.get("/v1/queue", params={"order": "interleaved", "limit": 3}, headers=AUTH).json()
    assert [i["post"]["post_id"] for i in body] == ["sev3", "alert-big", "low-a"]
    default = client.get("/v1/queue", params={"limit": 3}, headers=AUTH).json()
    assert default[2]["post"]["post_id"] == "alert-small"  # API default stays triage
