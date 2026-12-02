"""API tests with TestClient, FakeScorer and in-file fakes injected through
``app.dependency_overrides``."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hhd.api import deps
from hhd.api.app import create_app
from hhd.config import Settings
from hhd.pipeline import Pipeline
from hhd.schemas import (
    AggregatorSignal,
    Appeal,
    AuditRecord,
    ModerationResult,
    PostRecord,
    ReasonerOutput,
    ReviewDecision,
    RouterDecision,
    ScoreRecord,
    utcnow,
)
from hhd.testing import FakeScorer

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeRouter:
    def __init__(self, settings: Settings, thresholds: dict | None = None) -> None:
        self.thresholds = thresholds or {
            "default": {"low": settings.threshold_low, "high": settings.threshold_high, "strict": settings.threshold_strict}
        }

    def route(self, score: ScoreRecord) -> RouterDecision:
        d = self.thresholds["default"]
        risk = score.risk
        band = "pass" if risk < d["low"] else "auto_label" if risk >= d["high"] else "escalate"
        return RouterDecision(post_id=score.post_id, band=band, score=risk, threshold_low=d["low"], threshold_high=d["high"])


class FakeReasoner:
    def judge(self, post: PostRecord, score: ScoreRecord, parent_text: str | None = None, thread_summary: str | None = None) -> ReasonerOutput:
        return ReasonerOutput(violation=True, category="hate", severity=2, policy_clause="H1", rationale="r", confidence=0.6)


class FakeAggregator:
    def add_flagged(self, post: PostRecord, target_id: str, ts: datetime) -> list[AggregatorSignal]:
        return []


class InMemoryRepo:
    def __init__(self) -> None:
        self.results: dict[str, ModerationResult] = {}
        self.reviews: dict[str, ReviewDecision] = {}
        self.appeals: dict[str, Appeal] = {}
        self.audit: list[AuditRecord] = []

    def save_result(self, result: ModerationResult) -> None:
        self.results[result.post.post_id] = result

    def get_result(self, post_id: str) -> ModerationResult | None:
        return self.results.get(post_id)

    def queue(
        self, limit: int = 50, offset: int = 0, min_severity: int = 0, **_: Any
    ) -> list[ModerationResult]:
        items = [
            r
            for r in self.results.values()
            if r.needs_review and r.post.post_id not in self.reviews and r.system_decision.severity >= min_severity
        ]
        return items[offset : offset + limit]

    def save_review(self, review: ReviewDecision) -> None:
        self.reviews[review.post_id] = review

    def create_appeal(self, appeal: Appeal) -> Appeal:
        self.appeals[appeal.post_id] = appeal
        return appeal

    def resolve_appeal(self, post_id: str, status: str, resolver_id: str) -> Appeal | None:
        appeal = self.appeals.get(post_id)
        if appeal is None:
            return None
        updated = appeal.model_copy(update={"status": status, "resolver_id": resolver_id, "resolved_at": utcnow()})
        self.appeals[post_id] = updated
        return updated

    def list_appeals(self, status: str | None = None) -> list[Appeal]:
        return [a for a in self.appeals.values() if status is None or a.status == status]

    def append_audit(self, record: AuditRecord) -> None:
        self.audit.append(record)

    def list_audit(self, limit: int = 100, offset: int = 0) -> list[AuditRecord]:
        return self.audit[offset : offset + limit]

    def stats(self) -> dict[str, Any]:
        n = len(self.results)
        escalated = sum(1 for r in self.results.values() if r.router.band == "escalate")
        overturned = sum(
            1 for pid, rv in self.reviews.items() if rv.decision.action != self.results[pid].system_decision.action
        )
        return {
            "results": n,
            "reviews": len(self.reviews),
            "appeals": len(self.appeals),
            "escalation_rate": escalated / n if n else 0.0,
            "overturn_rate": overturned / len(self.reviews) if self.reviews else 0.0,
        }


def fake_make_audit(
    obj: Any, settings: Settings, automated: bool, reviewer_id: str | None = None, **_: Any
) -> AuditRecord:
    if isinstance(obj, ModerationResult):
        post, decision, model_version = obj.post, obj.system_decision, obj.score.model_version
        platform, ref = post.platform, post.uri or post.post_id
    else:  # ReviewDecision
        decision, model_version, platform, ref = obj.decision, settings.model_version, "bluesky", obj.post_id
    return AuditRecord(
        audit_id=uuid.uuid4().hex,
        post_id=obj.post_id if not isinstance(obj, ModerationResult) else obj.post.post_id,
        platform=platform,
        content_ref=hashlib.sha256(ref.encode()).hexdigest(),
        decision=decision,
        ground={"basis": "terms", "policy_clause": decision.policy_clause, "policy_version": settings.policy_version},
        automated=automated,
        model_version=model_version,
        policy_version=settings.policy_version,
        reviewer_id=reviewer_id,
    )


def identity_normaliser(post: PostRecord) -> PostRecord:
    return post.model_copy(update={"text_norm": post.text.lower(), "lang": "en"})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, api_token=TOKEN)


@pytest.fixture
def repo() -> InMemoryRepo:
    return InMemoryRepo()


@pytest.fixture
def pipeline(settings: Settings, repo: InMemoryRepo) -> Pipeline:
    return Pipeline(
        settings=settings,
        scorer=FakeScorer(),
        router=FakeRouter(settings),
        reasoner=FakeReasoner(),
        aggregator=FakeAggregator(),
        repo=repo,
        normaliser=identity_normaliser,
        audit_factory=fake_make_audit,
    )


@pytest.fixture
def client(settings: Settings, repo: InMemoryRepo, pipeline: Pipeline) -> Iterator[TestClient]:
    deps.reset_state()
    app = create_app()
    app.dependency_overrides[deps.get_settings] = lambda: settings
    app.dependency_overrides[deps.get_repo] = lambda: repo
    app.dependency_overrides[deps.get_pipeline] = lambda: pipeline
    app.dependency_overrides[deps.get_scorer] = lambda: pipeline.scorer
    app.dependency_overrides[deps.get_audit_factory] = lambda: fake_make_audit
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    deps.reset_state()


def post_payload(text: str, post_id: str = "p1", platform: str = "bluesky") -> dict[str, Any]:
    return {
        "post": {
            "post_id": post_id,
            "platform": platform,
            "author_id": "a1",
            "text": text,
            "uri": f"at://did:plc:x/app.bsky.feed.post/{post_id}",
        }
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_health_is_open(client: TestClient, settings: Settings) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_version"] == settings.model_version
    assert body["policy_version"] == settings.policy_version


@pytest.mark.parametrize(
    "method,path",
    [("post", "/score"), ("get", "/queue"), ("get", "/stats"), ("get", "/policy"), ("get", "/settings/strength")],
)
def test_auth_required(client: TestClient, method: str, path: str) -> None:
    kwargs: dict[str, Any] = {"json": {"texts": ["x"]}} if method == "post" else {}
    r = getattr(client, method)(path, **kwargs)
    assert r.status_code == 401
    bad = getattr(client, method)(path, headers={"Authorization": "Bearer wrong"}, **kwargs)
    assert bad.status_code == 401


def test_cors_allows_dashboard_origin(client: TestClient) -> None:
    r = client.options(
        "/queue",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_score_endpoint(client: TestClient) -> None:
    r = client.post("/score", json={"texts": ["fine", "[hate] x"]}, headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 2
    assert body[1]["hate3"]["hate"] > 0.9
    assert body[0]["model_version"] == "fake-0.0.1"
    assert client.post("/score", json={"texts": []}, headers=AUTH).status_code == 422


def test_moderate_and_queue_and_result(client: TestClient, repo: InMemoryRepo) -> None:
    r = client.post("/moderate", json=post_payload("[maybe] escalate me"), headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["router"]["band"] == "escalate"
    assert body["reasoner"]["policy_clause"] == "H1"
    assert body["needs_review"] is True
    assert body["system_decision"]["action"] == "warn"

    r2 = client.post("/moderate", json=post_payload("clean text", post_id="p2"), headers=AUTH)
    assert r2.json()["needs_review"] is False

    q = client.get("/queue", headers=AUTH, params={"limit": 10, "offset": 0, "min_severity": 0}).json()
    assert [item["post"]["post_id"] for item in q] == ["p1"]
    assert client.get("/queue", headers=AUTH, params={"min_severity": 3}).json() == []

    res = client.get("/results/p1", headers=AUTH)
    assert res.status_code == 200 and res.json()["post"]["post_id"] == "p1"
    assert client.get("/results/nope", headers=AUTH).status_code == 404
    assert len(repo.audit) == 2


def test_reviews_write_audit_and_leave_queue(client: TestClient, repo: InMemoryRepo) -> None:
    client.post("/moderate", json=post_payload("[maybe] escalate me"), headers=AUTH)
    review = {
        "post_id": "p1",
        "reviewer_id": "rev1",
        "decision": {"action": "none", "category": "none", "severity": 0, "policy_clause": "E1", "confidence": 1.0},
        "note": "counter speech",
    }
    r = client.post("/reviews", json=review, headers=AUTH)
    assert r.status_code == 201
    assert r.json()["reviewer_id"] == "rev1"
    assert client.get("/queue", headers=AUTH).json() == []
    assert repo.audit[-1].automated is False and repo.audit[-1].reviewer_id == "rev1"
    assert client.post("/reviews", json={**review, "post_id": "missing"}, headers=AUTH).status_code == 404

    stats = client.get("/stats", headers=AUTH).json()
    assert stats["reviews"] == 1 and stats["overturn_rate"] == 1.0


def test_appeals_flow(client: TestClient) -> None:
    body = {"post_id": "p1", "appellant_id": "u1", "text": "this was satire"}
    assert client.post("/appeals", json=body, headers=AUTH).status_code == 404  # no result yet
    client.post("/moderate", json=post_payload("[hate] x"), headers=AUTH)
    r = client.post("/appeals", json={**body, "status": "upheld"}, headers=AUTH)
    assert r.status_code == 201 and r.json()["status"] == "open"  # clients cannot pre-resolve
    assert client.post("/appeals", json=body, headers=AUTH).status_code == 409  # one open appeal per post
    assert len(client.get("/appeals", headers=AUTH, params={"status": "open"}).json()) == 1
    assert client.get("/appeals", headers=AUTH, params={"status": "upheld"}).json() == []
    r2 = client.post("/appeals/p1/resolve", json={"status": "overturned", "resolver_id": "rev1"}, headers=AUTH)
    assert r2.status_code == 200
    assert r2.json()["status"] == "overturned" and r2.json()["resolver_id"] == "rev1"
    again = client.post("/appeals/p1/resolve", json={"status": "upheld", "resolver_id": "rev2"}, headers=AUTH)
    assert again.status_code == 409
    assert client.post("/appeals/zzz/resolve", json={"status": "upheld", "resolver_id": "r"}, headers=AUTH).status_code == 404
    assert client.get("/appeals", headers=AUTH, params={"status": "bogus"}).status_code == 422


def test_audit_listing(client: TestClient) -> None:
    client.post("/moderate", json=post_payload("a"), headers=AUTH)
    client.post("/moderate", json=post_payload("b", post_id="p2"), headers=AUTH)
    records = client.get("/audit", headers=AUTH, params={"limit": 1, "offset": 1}).json()
    assert len(records) == 1 and records[0]["post_id"] == "p2"
    assert records[0]["automated"] is True and "redress" in records[0]


def test_policy_endpoint(client: TestClient) -> None:
    r = client.get("/policy", headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert "Action matrix" in body["text"] or "action matrix" in body["text"].lower()
    assert body["version"]


def test_settings_strength_persists_and_changes_routing(client: TestClient, pipeline: Pipeline) -> None:
    assert client.get("/settings/strength", headers=AUTH).json()["strength"] == "low"
    r = client.put("/settings/strength", json={"strength": "high"}, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["thresholds"]["low"] == 0.20 and r.json()["thresholds"]["high"] == 0.85
    assert client.get("/settings/strength", headers=AUTH).json()["strength"] == "high"
    assert pipeline.router.thresholds["default"]["high"] == 0.85
    res = client.post("/moderate", json=post_payload("[insult] x"), headers=AUTH).json()
    assert res["router"]["band"] == "auto_label"
    assert client.put("/settings/strength", json={"strength": "max"}, headers=AUTH).status_code == 422


def test_settings_allowlist_persists_and_softens_band(client: TestClient) -> None:
    assert client.get("/settings/allowlist", headers=AUTH).json() == {"allowlist": []}
    r = client.put("/settings/allowlist", json={"allowlist": ["quote", " [hate] ", ""]}, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["allowlist"] == ["[hate]", "quote"]
    assert client.get("/settings/allowlist", headers=AUTH).json()["allowlist"] == ["[hate]", "quote"]
    res = client.post("/moderate", json=post_payload("[hate] quoted for research"), headers=AUTH).json()
    # auto_label is softened to escalate (reasoner + review), never straight to pass
    assert res["router"]["band"] == "escalate" and res["router"]["reason"].startswith("allowlist:")
    assert res["needs_review"] is True


def test_settings_reject_unknown_fields(client: TestClient) -> None:
    client.put("/settings/allowlist", json={"allowlist": ["quote"]}, headers=AUTH)
    # The old dashboard sent {"words": [...]} / {"level": "High"}; both must fail loudly,
    # never silently clear the allow-list.
    assert client.put("/settings/allowlist", json={"words": ["x"]}, headers=AUTH).status_code == 422
    assert client.get("/settings/allowlist", headers=AUTH).json()["allowlist"] == ["quote"]
    assert client.put("/settings/strength", json={"level": "High"}, headers=AUTH).status_code == 422


def test_score_batch_is_capped(client: TestClient) -> None:
    assert client.post("/score", json={"texts": ["x"] * 257}, headers=AUTH).status_code == 422


def test_openapi_has_tags(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    names = {t["name"] for t in spec["tags"]}
    assert {"health", "scoring", "queue", "appeals", "audit", "policy", "settings"} <= names
    assert spec["paths"]["/v1/moderate"]["post"]["tags"] == ["scoring"]
