"""Tests for storage (SQLAlchemy repo over in-memory SQLite) and audit record construction."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from hhd.audit import make_audit
from hhd.config import Settings
from hhd.schemas import (
    AggregatorSignal,
    Appeal,
    AuditRecord,
    Decision,
    ModerationResult,
    PostRecord,
    ReasonerOutput,
    ReviewDecision,
    RouterDecision,
    SignalName,
)
from hhd.storage.db import init_db
from hhd.storage.repo import Repo
from hhd.testing import FakeScorer

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, model_version="fast-test", policy_version="policy-1.0.0")


@pytest.fixture
def repo() -> Repo:
    return Repo(init_db("sqlite+pysqlite:///:memory:"))


def make_result(
    pid: str,
    text: str = "[insult] you",
    action: str = "warn",
    severity: int = 2,
    band: str = "escalate",
    needs_review: bool = True,
    with_reasoner: bool = True,
    created_at: datetime | None = None,
) -> ModerationResult:
    post = PostRecord(
        post_id=pid,
        platform="bluesky",
        author_id="author",
        text=text,
        text_norm=text.lower(),
        uri=f"at://did:plc:x/app.bsky.feed.post/{pid}",
        cid="bafy",
    )
    score = FakeScorer().score_texts([text])[0].model_copy(update={"post_id": pid})
    router = RouterDecision(post_id=pid, band=band, score=score.risk, threshold_low=0.3, threshold_high=0.92)
    reasoner = (
        ReasonerOutput(
            violation=action != "none",
            category="harassment" if action != "none" else "none",
            target=[],
            severity=severity,
            policy_clause="R1" if action != "none" else "none",
            rationale="r",
            confidence=0.9,
            provider="stub",
            model="stub",
            policy_version="policy-1.0.0",
        )
        if with_reasoner
        else None
    )
    signals = [
        AggregatorSignal(
            signal=SignalName.pile_on,
            target_id="victim",
            author_ids=["author"],
            post_ids=[pid],
            count=3,
            window_start=T0,
            window_end=T0 + timedelta(hours=1),
            level="watch",
        )
    ]
    kwargs = {"created_at": created_at} if created_at else {}
    return ModerationResult(
        post=post,
        score=score,
        router=router,
        reasoner=reasoner,
        signals=signals,
        system_decision=Decision(
            action=action,
            category="harassment" if action != "none" else "none",
            severity=severity,
            policy_clause="R1" if action != "none" else "none",
            confidence=0.9,
        ),
        needs_review=needs_review,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# init_db / schema
# ---------------------------------------------------------------------------


def test_init_db_creates_tables() -> None:
    engine = init_db("sqlite+pysqlite:///:memory:")
    tables = set(inspect(engine).get_table_names())
    assert {"posts", "scores", "results", "reviews", "appeals", "audit", "flagged_events", "training_store"} <= tables


def test_init_db_file_path(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url = f"sqlite:///{(tmp_path / 'hhd.db').as_posix()}"
    engine = init_db(url)
    assert "results" in inspect(engine).get_table_names()
    assert (tmp_path / "hhd.db").exists()


# ---------------------------------------------------------------------------
# results and queue
# ---------------------------------------------------------------------------


def test_save_and_get_result_roundtrip(repo: Repo) -> None:
    result = make_result("p1")
    repo.save_result(result)
    loaded = repo.get_result("p1")
    assert loaded is not None
    assert loaded.post.uri == result.post.uri
    assert loaded.score.hate3 == result.score.hate3
    assert loaded.reasoner is not None and loaded.reasoner.policy_clause == "R1"
    assert loaded.signals[0].signal == SignalName.pile_on
    assert loaded.system_decision.action == "warn"
    assert loaded.created_at == result.created_at


def test_get_result_missing(repo: Repo) -> None:
    assert repo.get_result("nope") is None


def test_save_result_upserts(repo: Repo) -> None:
    repo.save_result(make_result("p1", action="warn"))
    repo.save_result(make_result("p1", action="hide", severity=3))
    loaded = repo.get_result("p1")
    assert loaded is not None and loaded.system_decision.action == "hide"
    assert repo.stats()["posts"] == 1


def test_queue_filters_needs_review_and_unreviewed(repo: Repo) -> None:
    repo.save_result(make_result("p1", needs_review=True, severity=2))
    repo.save_result(make_result("p2", needs_review=False))
    repo.save_result(make_result("p3", needs_review=True, severity=3))
    repo.save_result(make_result("p4", needs_review=True, severity=1))
    ids = [r.post.post_id for r in repo.queue(limit=10, offset=0, min_severity=0)]
    assert set(ids) == {"p1", "p3", "p4"}
    assert ids[0] == "p3"  # highest severity first

    repo.save_review(ReviewDecision(post_id="p3", reviewer_id="rev", decision=Decision(action="hide")))
    ids = [r.post.post_id for r in repo.queue(limit=10, offset=0, min_severity=0)]
    assert set(ids) == {"p1", "p4"}

    ids = [r.post.post_id for r in repo.queue(limit=10, offset=0, min_severity=2)]
    assert ids == ["p1"]

    assert len(repo.queue(limit=1, offset=0, min_severity=0)) == 1
    assert len(repo.queue(limit=10, offset=1, min_severity=0)) == 1


# ---------------------------------------------------------------------------
# reviews and training store
# ---------------------------------------------------------------------------


def test_save_review_appends_training_store(repo: Repo) -> None:
    repo.save_result(make_result("p1"))
    review = ReviewDecision(
        post_id="p1", reviewer_id="rev", decision=Decision(action="none", category="none"), note="counter speech"
    )
    repo.save_review(review)
    rows = repo.training_rows()
    assert len(rows) == 1
    assert rows[0]["post_id"] == "p1"
    assert rows[0]["text"] == "[insult] you"
    assert rows[0]["label"]["action"] == "none"
    assert rows[0]["provenance"]["reviewer_id"] == "rev"
    assert repo.get_review("p1") is not None and repo.get_review("p1").note == "counter speech"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# appeals
# ---------------------------------------------------------------------------


def test_appeal_lifecycle(repo: Repo) -> None:
    repo.save_result(make_result("p1"))
    created = repo.create_appeal(Appeal(post_id="p1", appellant_id="author", text="this was satire"))
    assert created.status == "open"
    assert [a.post_id for a in repo.list_appeals("open")] == ["p1"]
    assert repo.list_appeals("upheld") == []
    assert len(repo.list_appeals(None)) == 1

    resolved = repo.resolve_appeal("p1", "overturned", "rev2")
    assert resolved is not None
    assert resolved.status == "overturned" and resolved.resolver_id == "rev2" and resolved.resolved_at is not None
    assert repo.list_appeals("open") == []
    assert repo.list_appeals("overturned")[0].post_id == "p1"
    assert repo.resolve_appeal("missing", "upheld", "r") is None


# ---------------------------------------------------------------------------
# audit (append-only)
# ---------------------------------------------------------------------------


def test_audit_append_and_list(repo: Repo, settings: Settings) -> None:
    for i in range(3):
        result = make_result(f"p{i}")
        repo.append_audit(make_audit(result, settings, automated=True))
    records = repo.list_audit(limit=2, offset=0)
    assert len(records) == 2 and all(isinstance(r, AuditRecord) for r in records)
    assert len(repo.list_audit(limit=10, offset=2)) == 1
    assert repo.list_audit(limit=10, offset=0)[0].post_id == "p2"  # newest first


def test_audit_duplicate_id_rejected(repo: Repo, settings: Settings) -> None:
    rec = make_audit(make_result("p1"), settings, automated=True)
    repo.append_audit(rec)
    with pytest.raises(IntegrityError):
        repo.append_audit(rec)


def test_repo_has_no_audit_mutation_methods() -> None:
    names = [n for n in dir(Repo) if not n.startswith("_")]
    assert not any("delete_audit" in n or "update_audit" in n for n in names)
    assert "append_audit" in names and "list_audit" in names


# ---------------------------------------------------------------------------
# flagged events
# ---------------------------------------------------------------------------


def test_flagged_events_since(repo: Repo) -> None:
    repo.add_flagged_event("a1", "victim", "p1", T0)
    repo.add_flagged_event("a2", "victim", "p2", T0 + timedelta(hours=2))
    repo.add_flagged_event("a2", "victim", "p2", T0 + timedelta(hours=2))  # idempotent on post_id
    rows = repo.flagged_events(since=T0 + timedelta(hours=1))
    assert [r["post_id"] for r in rows] == ["p2"]
    assert rows[0]["author_id"] == "a2" and rows[0]["target_id"] == "victim"
    assert rows[0]["ts"].tzinfo is not None
    assert len(repo.flagged_events(since=T0 - timedelta(days=1))) == 2


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


def test_stats_empty(repo: Repo) -> None:
    s = repo.stats()
    assert s == {
        "posts": 0,
        "flagged": 0,
        "escalated": 0,
        "auto_labelled": 0,
        "passed": 0,
        "needs_review": 0,
        "reviewed": 0,
        "escalation_rate": 0.0,
        "overturn_rate": 0.0,
        "open_appeals": 0,
    }


def test_stats_rates(repo: Repo) -> None:
    repo.save_result(make_result("p1", action="warn", band="escalate"))
    repo.save_result(make_result("p2", action="none", band="pass", needs_review=False, with_reasoner=False))
    repo.save_result(make_result("p3", action="warn", band="auto_label"))
    repo.save_result(make_result("p4", action="hide", band="escalate"))
    repo.save_review(ReviewDecision(post_id="p1", reviewer_id="r", decision=Decision(action="warn")))  # agrees
    repo.save_review(ReviewDecision(post_id="p4", reviewer_id="r", decision=Decision(action="none")))  # overturn
    repo.create_appeal(Appeal(post_id="p3", appellant_id="author", text="x"))
    s = repo.stats()
    assert s["posts"] == 4
    assert s["flagged"] == 3
    assert s["escalated"] == 2
    assert s["reviewed"] == 2
    assert s["escalation_rate"] == pytest.approx(0.5)
    assert s["overturn_rate"] == pytest.approx(0.5)
    assert s["open_appeals"] == 1
    assert s["auto_labelled"] == 1 and s["passed"] == 1
    assert s["needs_review"] == 1  # p3: queued, not yet reviewed


def test_re_review_replaces_training_row(repo: Repo) -> None:
    repo.save_result(make_result("p1", action="warn", band="escalate"))
    repo.save_review(ReviewDecision(post_id="p1", reviewer_id="r1", decision=Decision(action="warn")))
    repo.save_review(ReviewDecision(post_id="p1", reviewer_id="r2", decision=Decision(action="none")))
    rows = [r for r in repo.training_rows() if r["post_id"] == "p1"]
    assert len(rows) == 1
    assert rows[0]["provenance"]["reviewer_id"] == "r2"


# ---------------------------------------------------------------------------
# make_audit
# ---------------------------------------------------------------------------


def test_make_audit_from_result(settings: Settings) -> None:
    result = make_result("p1")
    rec = make_audit(result, settings, automated=True)
    assert len(rec.audit_id) == 32 and int(rec.audit_id, 16) >= 0
    assert rec.post_id == "p1" and rec.platform == "bluesky"
    assert rec.content_ref == hashlib.sha256(result.post.uri.encode("utf-8")).hexdigest()  # type: ignore[union-attr]
    assert rec.decision == result.system_decision
    assert {k: rec.ground[k] for k in ("basis", "policy_clause", "policy_version")} == {
        "basis": "terms",
        "policy_clause": "R1",
        "policy_version": "policy-1.0.0",
    }
    assert rec.ground["explanation"] and rec.ground["legal_ground"] is None
    assert rec.automated is True and rec.automated_detection is True
    assert rec.model_version == result.score.model_version
    assert rec.policy_version == "policy-1.0.0"
    assert rec.reviewer_id is None
    assert "appeal" in rec.redress


def test_make_audit_content_ref_falls_back_to_post_id(settings: Settings) -> None:
    result = make_result("p9")
    result.post.uri = None
    rec = make_audit(result, settings, automated=True)
    assert rec.content_ref == hashlib.sha256(b"p9").hexdigest()


def test_make_audit_from_review(settings: Settings) -> None:
    result = make_result("p1")
    review = ReviewDecision(post_id="p1", reviewer_id="rev", decision=Decision(action="none", policy_clause="E1"))
    rec = make_audit(review, settings, automated=False, reviewer_id="rev", post=result.post)
    assert rec.automated is False and rec.reviewer_id == "rev"
    assert rec.decision.policy_clause == "E1" and rec.ground["policy_clause"] == "E1"
    assert rec.model_version == settings.model_version
    assert rec.content_ref == hashlib.sha256(result.post.uri.encode("utf-8")).hexdigest()  # type: ignore[union-attr]
    assert rec.platform == "bluesky"


def test_make_audit_review_without_post_falls_back(settings: Settings) -> None:
    review = ReviewDecision(post_id="p1", reviewer_id="rev", decision=Decision())
    rec = make_audit(review, settings, automated=False, reviewer_id="rev")
    assert rec.post_id == "p1"
    assert rec.platform == "dataset"
    assert rec.content_ref == hashlib.sha256(b"p1").hexdigest()
    assert rec.automated is False and rec.reviewer_id == "rev"


def test_make_audit_ids_unique(settings: Settings) -> None:
    result = make_result("p1")
    assert make_audit(result, settings, automated=True).audit_id != make_audit(result, settings, automated=True).audit_id
