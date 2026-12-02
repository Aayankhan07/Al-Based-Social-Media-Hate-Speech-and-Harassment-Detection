"""Tests for the action matrix, the pipeline orchestration and the action sinks.

All collaborators are in-file fakes so this file does not depend on the router,
reasoner, aggregator or storage modules.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from hhd.actions.discord_actions import TIMEOUT_DURATION, DiscordSink, parse_discord_uri
from hhd.actions.labeler_client import LabelerClient
from hhd.actions.policy_matrix import decide, needs_review
from hhd.config import Settings
from hhd.pipeline import HIGH_STRENGTH_THRESHOLDS, Pipeline, decision_from_score
from hhd.schemas import (
    AggregatorSignal,
    AuditRecord,
    Decision,
    ModerationResult,
    PostRecord,
    ReasonerOutput,
    RouterDecision,
    ScoreRecord,
    SignalName,
)
from hhd.testing import FakeScorer

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeRouter:
    def __init__(self, settings: Settings, thresholds: dict | None = None) -> None:
        self.settings = settings
        self.thresholds = thresholds or {
            "default": {
                "low": settings.threshold_low,
                "high": settings.threshold_high,
                "strict": settings.threshold_strict,
            }
        }

    def route(self, score: ScoreRecord) -> RouterDecision:
        d = self.thresholds["default"]
        risk = score.risk
        band = "pass" if risk < d["low"] else "auto_label" if risk >= d["high"] else "escalate"
        return RouterDecision(
            post_id=score.post_id,
            band=band,
            score=risk,
            threshold_low=d["low"],
            threshold_high=d["high"],
            target_group=score.top_target,
            reason="default",
        )


class FakeReasoner:
    def __init__(self, output: ReasonerOutput | None = None) -> None:
        self.output = output
        self.calls: list[tuple[PostRecord, str | None]] = []

    def judge(
        self,
        post: PostRecord,
        score: ScoreRecord,
        parent_text: str | None = None,
        thread_summary: str | None = None,
    ) -> ReasonerOutput:
        self.calls.append((post, parent_text))
        if self.output is not None:
            return self.output
        low = post.text.lower()
        if "[hate]" in low or "[maybe]" in low:
            return ReasonerOutput(
                violation=True, category="hate", target=["other"], severity=2, policy_clause="H1",
                rationale="marker", confidence=0.9,
            )
        if "[insult]" in low:
            return ReasonerOutput(
                violation=True, category="harassment", severity=2, policy_clause="R1",
                rationale="marker", confidence=0.9,
            )
        return ReasonerOutput(
            violation=False, category="none", severity=0, policy_clause="none", rationale="clean", confidence=0.9
        )


class FakeAggregator:
    def __init__(self, signals: list[AggregatorSignal] | None = None) -> None:
        self.signals = signals or []
        self.calls: list[tuple[str, str, datetime]] = []

    def add_flagged(self, post: PostRecord, target_id: str, ts: datetime) -> list[AggregatorSignal]:
        self.calls.append((post.post_id, target_id, ts))
        return list(self.signals)


class InMemoryRepo:
    def __init__(self) -> None:
        self.results: dict[str, ModerationResult] = {}
        self.audit: list[AuditRecord] = []
        self.reviews: list[Any] = []

    def save_result(self, result: ModerationResult) -> None:
        self.results[result.post.post_id] = result

    def append_audit(self, record: AuditRecord) -> None:
        self.audit.append(record)


def fake_audit(result: ModerationResult, settings: Settings, automated: bool, reviewer_id: str | None = None) -> AuditRecord:
    ref = hashlib.sha256((result.post.uri or result.post.post_id).encode()).hexdigest()
    return AuditRecord(
        audit_id=uuid.uuid4().hex,
        post_id=result.post.post_id,
        platform=result.post.platform,
        content_ref=ref,
        decision=result.system_decision,
        ground={"basis": "terms", "policy_clause": result.system_decision.policy_clause, "policy_version": settings.policy_version},
        automated=automated,
        model_version=result.score.model_version,
        policy_version=settings.policy_version,
        reviewer_id=reviewer_id,
    )


def identity_normaliser(post: PostRecord) -> PostRecord:
    return post.model_copy(update={"text_norm": post.text.lower(), "lang": "en"})


class RecordingSink:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.seen: list[ModerationResult] = []

    def apply(self, result: ModerationResult) -> None:
        if self.fail:
            raise RuntimeError("sink down")
        self.seen.append(result)


def make_post(text: str, platform: str = "bluesky", **kw: Any) -> PostRecord:
    return PostRecord(post_id=kw.pop("post_id", "p1"), platform=platform, author_id="a1", text=text, uri=kw.pop("uri", "at://did:plc:x/app.bsky.feed.post/1"), **kw)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)


@pytest.fixture
def parts(settings: Settings) -> dict[str, Any]:
    return {
        "settings": settings,
        "scorer": FakeScorer(),
        "router": FakeRouter(settings),
        "reasoner": FakeReasoner(),
        "aggregator": FakeAggregator(),
        "repo": InMemoryRepo(),
        "normaliser": identity_normaliser,
        "audit_factory": fake_audit,
    }


def build(parts: dict[str, Any], **override: Any) -> Pipeline:
    return Pipeline(**{**parts, **override})


# ---------------------------------------------------------------------------
# policy_matrix.decide: every cell of section 10
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("category", ["none", "offensive"])
@pytest.mark.parametrize("severity", [0, 1, 2, 3])
@pytest.mark.parametrize("platform", ["bluesky", "discord"])
def test_decide_non_violating_is_none(category: str, severity: int, platform: str) -> None:
    assert decide(category, severity, platform, "auto_label", True) == "none"


@pytest.mark.parametrize("category", ["hate", "harassment"])
@pytest.mark.parametrize("severity", [0, 1])
@pytest.mark.parametrize("platform", ["bluesky", "discord"])
def test_decide_low_severity_no_label(category: str, severity: int, platform: str) -> None:
    assert decide(category, severity, platform, "auto_label", True) == "none"


@pytest.mark.parametrize("category", ["hate", "harassment"])
def test_decide_bluesky_sev2_warn(category: str) -> None:
    assert decide(category, 2, "bluesky", "auto_label", False) == "warn"
    assert decide(category, 2, "bluesky", "escalate", True) == "warn"


@pytest.mark.parametrize("category", ["hate", "harassment"])
def test_decide_bluesky_sev3_warn_unless_strict(category: str) -> None:
    assert decide(category, 3, "bluesky", "auto_label", False) == "warn"
    assert decide(category, 3, "bluesky", "auto_label", True) == "hide"


@pytest.mark.parametrize("category", ["hate", "harassment"])
def test_decide_discord_sev2_warn(category: str) -> None:
    assert decide(category, 2, "discord", "auto_label", True) == "warn"


@pytest.mark.parametrize("category", ["hate", "harassment"])
def test_decide_discord_sev3_flag_unless_strict(category: str) -> None:
    # FR-27: below the strict threshold Discord only flags (warn = mod-log message)
    assert decide(category, 3, "discord", "auto_label", False) == "warn"
    assert decide(category, 3, "discord", "auto_label", True) == "delete"


def test_decide_pass_band_never_acts() -> None:
    assert decide("hate", 3, "bluesky", "pass", True) == "none"
    assert decide("harassment", 3, "discord", "pass", True) == "none"


def test_decide_never_deletes_on_bluesky() -> None:
    for sev in (0, 1, 2, 3):
        for strict in (True, False):
            assert decide("hate", sev, "bluesky", "auto_label", strict) in {"none", "warn", "hide"}


def test_decide_dataset_follows_bluesky() -> None:
    assert decide("hate", 3, "dataset", "auto_label", True) == "hide"
    assert decide("hate", 2, "dataset", "auto_label", False) == "warn"


# ---------------------------------------------------------------------------
# policy_matrix.needs_review
# ---------------------------------------------------------------------------


def test_needs_review_escalated_always() -> None:
    assert needs_review("none", 0, "escalate", "none", confidence=0.99)


@pytest.mark.parametrize("action", ["hide", "delete", "timeout"])
def test_needs_review_strong_actions(action: str) -> None:
    assert needs_review("hate", 3, "auto_label", action, confidence=0.99)


def test_needs_review_h5_clause() -> None:
    assert needs_review("hate", 2, "auto_label", "warn", policy_clause="H5", confidence=0.99)


def test_needs_review_sev1_violation_waits_for_reviewer() -> None:
    assert needs_review("hate", 1, "auto_label", "none", confidence=0.99)
    assert needs_review("harassment", 1, "auto_label", "none", confidence=0.99)


def test_needs_review_sev2_confidence_rule() -> None:
    assert needs_review("hate", 2, "auto_label", "warn", confidence=0.79)
    assert not needs_review("hate", 2, "auto_label", "warn", confidence=0.81)


def test_needs_review_signals_and_low_confidence() -> None:
    assert needs_review("harassment", 2, "auto_label", "warn", confidence=0.95, has_signals=True)
    assert needs_review("offensive", 1, "auto_label", "none", confidence=0.5)


def test_needs_review_clean_pass_is_false() -> None:
    assert not needs_review("none", 0, "pass", "none")
    assert not needs_review("offensive", 1, "auto_label", "none", confidence=0.9)


# ---------------------------------------------------------------------------
# Pipeline.process
# ---------------------------------------------------------------------------


def test_pass_band_skips_reasoner_and_aggregator(parts: dict[str, Any]) -> None:
    p = build(parts)
    res = p.process(make_post("have a nice day"))
    assert res.router.band == "pass"
    assert res.reasoner is None
    assert res.system_decision.action == "none"
    assert res.needs_review is False
    assert parts["reasoner"].calls == []
    assert parts["aggregator"].calls == []
    assert parts["repo"].results["p1"] is res
    assert len(parts["repo"].audit) == 1
    assert parts["repo"].audit[0].automated is True


def test_normaliser_runs_first_and_score_post_id_is_set(parts: dict[str, Any]) -> None:
    p = build(parts)
    res = p.process(make_post("Hello"))
    assert res.post.text_norm == "hello"
    assert res.score.post_id == "p1"
    assert res.router.post_id == "p1"


def test_auto_label_uses_score_not_reasoner(parts: dict[str, Any]) -> None:
    p = build(parts)
    res = p.process(make_post("[hate] [group:religion] x"))
    assert res.router.band == "auto_label"
    assert res.reasoner is None
    assert res.system_decision.category == "hate"
    assert res.system_decision.severity == 2
    assert res.system_decision.policy_clause == "H1"
    assert res.system_decision.target == ["religion"]
    assert res.system_decision.action == "warn"
    # top-level post: nobody is targeted, so the aggregator is not involved
    assert parts["aggregator"].calls == []


def test_top_level_posts_never_build_a_pile_on(parts: dict[str, Any]) -> None:
    from hhd.aggregate.aggregator import HarassmentAggregator

    p = build(parts, aggregator=HarassmentAggregator(parts["settings"]))
    for i in range(10):
        post = make_post("[insult] x", post_id=f"t{i}").model_copy(update={"author_id": f"author{i}"})
        res = p.process(post)
        assert res.signals == []
        assert res.system_decision.policy_clause == "R1"


def test_self_reply_is_not_targeting(parts: dict[str, Any]) -> None:
    p = build(parts)
    p.process(make_post("[insult] me", parent_author_id="a1"))  # make_post author is a1
    assert parts["aggregator"].calls == []


def test_flagged_events_are_persisted_when_repo_supports_it(parts: dict[str, Any]) -> None:
    saved: list[tuple[str, str, str]] = []

    class PersistingRepo(InMemoryRepo):
        def add_flagged_event(self, author_id: str, target_id: str, post_id: str, ts: datetime) -> None:
            saved.append((author_id, target_id, post_id))

    p = build(parts, repo=PersistingRepo())
    p.process(make_post("[insult] you", parent_author_id="victim"))
    assert saved == [("a1", "victim", "p1")]


def test_escalate_calls_reasoner_with_parent_text(parts: dict[str, Any]) -> None:
    p = build(parts)
    res = p.process(make_post("[maybe] something", parent_author_id="victim"), parent_text="parent")
    assert res.router.band == "escalate"
    assert res.reasoner is not None and res.reasoner.policy_clause == "H1"
    assert parts["reasoner"].calls[0][1] == "parent"
    assert res.system_decision.action == "warn"
    assert res.needs_review is True
    assert parts["aggregator"].calls[0][1] == "victim"


def test_escalate_non_violation_gives_none(parts: dict[str, Any]) -> None:
    out = ReasonerOutput(violation=False, category="none", severity=0, policy_clause="E1", rationale="x", confidence=0.9)
    p = build(parts, reasoner=FakeReasoner(out))
    res = p.process(make_post("[maybe] counter speech"))
    assert res.system_decision.category == "none"
    assert res.system_decision.action == "none"
    assert res.needs_review is True  # escalated items always queue
    assert parts["aggregator"].calls == []


def test_allowlist_softens_band_by_one_step(parts: dict[str, Any]) -> None:
    p = build(parts, allowlist=["[HATE]", "[maybe]"])
    # auto_label -> escalate: goes to the reasoner and the review queue, never straight to pass
    res = p.process(make_post("[hate] research quote"))
    assert res.router.band == "escalate"
    assert res.router.reason.startswith("allowlist:[hate]")
    assert res.needs_review is True
    assert len(parts["reasoner"].calls) == 1
    # escalate -> pass
    res2 = p.process(make_post("[maybe] reclaimed", post_id="p2"))
    assert res2.router.band == "pass" and res2.system_decision.action == "none"
    assert len(parts["reasoner"].calls) == 1
    p.set_allowlist([])
    assert p.process(make_post("[hate] research quote", post_id="p3")).router.band == "auto_label"


def test_allowlist_matches_whole_words_only(parts: dict[str, Any]) -> None:
    p = build(parts, allowlist=["ho"])
    # "ho" must not match inside "whole" / "hold": the post is routed normally
    assert p.process(make_post("[maybe] hold the whole thing")).router.band == "escalate"
    assert p.process(make_post("[maybe] ho ho", post_id="p2")).router.band == "pass"


def test_discord_strict_delete_and_timeout(parts: dict[str, Any]) -> None:
    p = build(parts)
    res = p.process(make_post("[threat] now", platform="discord", uri="1/2"))
    # FakeScorer threat risk 0.96 < strict 0.97 -> flag only (warn)
    assert res.system_decision.severity == 3
    assert res.system_decision.policy_clause == "R2"
    assert res.system_decision.action == "warn"
    assert res.needs_review is True
    p.threshold_strict = 0.95
    res2 = p.process(make_post("[threat] now", platform="discord", uri="1/3", post_id="p3"))
    assert res2.system_decision.action == "delete"


def test_signal_override_r5_and_r6(parts: dict[str, Any]) -> None:
    now = datetime.now(UTC)
    pile = AggregatorSignal(
        signal=SignalName.pile_on, target_id="v", author_ids=["a", "b"], post_ids=["x"], count=5,
        window_start=now - timedelta(hours=1), window_end=now, level="alert",
    )
    p = build(parts, aggregator=FakeAggregator([pile]))
    res = p.process(make_post("[insult] you", parent_author_id="v"))
    assert res.signals == [pile]
    assert res.system_decision.policy_clause == "R5"
    assert res.system_decision.category == "harassment"
    assert res.needs_review is True

    repeat = pile.model_copy(update={"signal": SignalName.repeat_targeting})
    p2 = build(parts, aggregator=FakeAggregator([repeat]))
    res2 = p2.process(make_post("[insult] you", parent_author_id="v", post_id="p2"))
    assert res2.system_decision.policy_clause == "R6"
    assert res2.system_decision.severity == 3


def test_watch_signal_does_not_override(parts: dict[str, Any]) -> None:
    now = datetime.now(UTC)
    watch = AggregatorSignal(
        signal=SignalName.pile_on, target_id="v", author_ids=["a"], post_ids=["x"], count=3,
        window_start=now, window_end=now, level="watch",
    )
    p = build(parts, aggregator=FakeAggregator([watch]))
    res = p.process(make_post("[insult] you", parent_author_id="v"))
    assert res.signals == [watch]
    assert res.system_decision.policy_clause == "R1"


def test_action_sinks_called_and_failures_logged(parts: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    good, bad = RecordingSink(), RecordingSink(fail=True)
    p = build(parts, actions=[bad, good])
    with caplog.at_level("ERROR"):
        res = p.process(make_post("[hate] x"))
    assert good.seen == [res]
    assert "sink down" in caplog.text or "RecordingSink failed" in caplog.text


def test_set_strength_adjusts_router_thresholds(parts: dict[str, Any]) -> None:
    p = build(parts)
    assert p.process(make_post("[maybe] x")).router.band == "escalate"  # risk 0.60 within [0.30, 0.92)
    p.set_strength("high")
    assert p.router.thresholds["default"]["low"] == HIGH_STRENGTH_THRESHOLDS["low"]
    assert p.router.thresholds["default"]["high"] == HIGH_STRENGTH_THRESHOLDS["high"]
    res = p.process(make_post("[insult] x", post_id="p2"))  # risk 0.95 >= 0.85
    assert res.router.band == "auto_label"
    p.set_strength("low")
    assert p.router.thresholds["default"]["high"] == parts["settings"].threshold_high
    with pytest.raises(ValueError):
        p.set_strength("medium")  # type: ignore[arg-type]


def test_set_strength_applies_to_per_target_overrides(settings: Settings) -> None:
    from hhd.router import Router

    rows = {"default": {"low": 0.30, "high": 0.92, "strict": 0.97}, "religion": {"low": 0.25, "high": 0.90}}
    parts_real = {
        "settings": settings,
        "scorer": FakeScorer(),
        "router": Router(settings, rows),
        "reasoner": FakeReasoner(),
        "aggregator": FakeAggregator(),
        "repo": InMemoryRepo(),
        "normaliser": identity_normaliser,
        "audit_factory": fake_audit,
    }
    p = build(parts_real)
    p.set_strength("high")
    assert p.router.row("religion")["low"] == 0.20 and p.router.row("religion")["high"] == 0.85
    assert p.router.row("default")["high"] == 0.85
    p.set_strength("low")
    assert p.router.row("religion") == {"low": 0.25, "high": 0.90, "strict": 0.97}
    assert p.router.row("default")["high"] == 0.92


def test_per_target_strict_threshold_is_used(settings: Settings) -> None:
    from hhd.router import Router

    # [threat] scores 0.96: below the default strict 0.97, above religion's 0.95
    rows = {"default": {"low": 0.30, "high": 0.92, "strict": 0.97}, "religion": {"strict": 0.95}}
    p = Pipeline(
        settings=settings, scorer=FakeScorer(), router=Router(settings, rows), reasoner=FakeReasoner(),
        aggregator=FakeAggregator(), repo=InMemoryRepo(), normaliser=identity_normaliser, audit_factory=fake_audit,
    )
    plain = p.process(make_post("[threat] now", platform="discord", uri="1/2"))
    assert plain.system_decision.action == "warn"
    targeted = p.process(make_post("[threat] [group:religion] now", platform="discord", uri="1/3", post_id="p2"))
    assert targeted.system_decision.action == "delete"


def test_decision_from_score_prefers_harassment_type() -> None:
    score = FakeScorer().score_texts(["[sexual] x"])[0]
    d = decision_from_score(score)
    assert d.category == "harassment"
    assert d.policy_clause == "R3"


# ---------------------------------------------------------------------------
# LabelerClient
# ---------------------------------------------------------------------------


def _result(action: str, platform: str = "bluesky", uri: str | None = "at://did:plc:x/app.bsky.feed.post/1") -> ModerationResult:
    post = PostRecord(post_id="p", platform=platform, author_id="a", text="t", uri=uri, cid="cid1")
    score = FakeScorer().score_texts(["t"])[0]
    return ModerationResult(
        post=post,
        score=score,
        router=RouterDecision(post_id="p", band="auto_label", score=0.95, threshold_low=0.3, threshold_high=0.92),
        system_decision=Decision(action=action, category="hate", severity=2, policy_clause="H1", confidence=0.9),
        needs_review=False,
    )


def test_labeler_client_posts_label_and_negate() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"path": request.url.path, "auth": request.headers.get("authorization"), "body": request.read()})
        return httpx.Response(200, json={"ok": True})

    client = LabelerClient("http://labeler.test", "tok", transport=httpx.MockTransport(handler))
    client.apply(_result("warn"))
    client.apply(_result("none"))
    client.apply(_result("warn", platform="discord", uri="1/2"))
    client.apply(_result("hide"))  # already labelled: no second emission
    client.negate("at://did:plc:x/app.bsky.feed.post/1", "hate-speech")
    assert len(seen) == 2
    assert seen[0]["path"] == "/label" and seen[0]["auth"] == "Bearer tok"
    # label values are the policy categories; warn/hide are user display settings
    assert b'"label":"hate-speech"' in seen[0]["body"] and b'"cid":"cid1"' in seen[0]["body"]
    assert b'"negate":true' in seen[1]["body"]


def test_labeler_client_raises_on_http_error() -> None:
    client = LabelerClient("http://labeler.test", None, transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        client.apply(_result("hide"))


# ---------------------------------------------------------------------------
# DiscordSink
# ---------------------------------------------------------------------------


class FakeMember:
    def __init__(self) -> None:
        self.timeouts: list[tuple[timedelta, str | None]] = []

    async def timeout(self, duration: timedelta, *, reason: str | None = None) -> None:
        self.timeouts.append((duration, reason))


class FakeMessage:
    def __init__(self) -> None:
        self.author = FakeMember()
        self.deleted = False
        self.replies: list[str] = []

    async def delete(self) -> None:
        self.deleted = True

    async def reply(self, content: str) -> None:
        self.replies.append(content)


class FakeChannel:
    def __init__(self, message: FakeMessage) -> None:
        self.message = message
        self.fetched: list[int] = []
        self.sent: list[str] = []

    async def fetch_message(self, message_id: int) -> FakeMessage:
        self.fetched.append(message_id)
        return self.message

    async def send(self, content: str) -> None:
        self.sent.append(content)


class FakeBot:
    def __init__(self, channel: FakeChannel, cached: bool = True) -> None:
        self.channel = channel
        self.cached = cached
        self.loop = None

    def get_channel(self, channel_id: int) -> FakeChannel | None:
        return self.channel if self.cached else None

    async def fetch_channel(self, channel_id: int) -> FakeChannel:
        return self.channel


def _discord_result(action: str) -> ModerationResult:
    return _result(action, platform="discord", uri="100/200")


def test_parse_discord_uri() -> None:
    assert parse_discord_uri("100/200") == (100, 200)
    with pytest.raises(ValueError):
        parse_discord_uri("nope")


def test_discord_sink_flags_always_and_enforces_only_strict() -> None:
    msg = FakeMessage()
    channel = FakeChannel(msg)
    sink = DiscordSink(FakeBot(channel), mod_log_channel_id=999)
    asyncio.run(sink.apply_async(_discord_result("warn")))
    # below strict: a mod-log flag only, nothing visible to the author
    assert channel.sent and "H1" in channel.sent[0]
    assert msg.replies == [] and msg.deleted is False and msg.author.timeouts == []
    asyncio.run(sink.apply_async(_discord_result("delete")))
    assert msg.deleted is True
    assert sink.performed == [("flag", "100/200"), ("flag", "100/200"), ("delete", "100/200")]


def test_discord_sink_strict_action_timeout_and_legacy_timeout() -> None:
    msg = FakeMessage()
    sink = DiscordSink(FakeBot(FakeChannel(msg)), strict_action="timeout")
    asyncio.run(sink.apply_async(_discord_result("delete")))
    assert msg.deleted is False
    assert msg.author.timeouts[0][0] == TIMEOUT_DURATION == timedelta(hours=1)
    with pytest.raises(ValueError):
        DiscordSink(FakeBot(FakeChannel(msg)), strict_action="ban")


def test_discord_sink_dry_run_touches_nothing() -> None:
    msg = FakeMessage()
    channel = FakeChannel(msg)
    sink = DiscordSink(FakeBot(channel), dry_run=True, mod_log_channel_id=999)
    asyncio.run(sink.apply_async(_discord_result("delete")))
    assert msg.deleted is False and channel.sent == [] and channel.fetched == []
    assert sink.performed == [("dry-run:flag", "100/200"), ("dry-run:delete", "100/200")]


def test_discord_sink_from_settings_defaults_to_dry_run() -> None:
    sink = DiscordSink.from_settings(FakeBot(FakeChannel(FakeMessage())), Settings(_env_file=None))
    assert sink.dry_run is True and sink.strict_action == "delete"


def test_discord_sink_sync_apply_and_skips() -> None:
    msg = FakeMessage()
    sink = DiscordSink(FakeBot(FakeChannel(msg), cached=False))
    sink.apply(_discord_result("delete"))  # no running loop -> asyncio.run
    assert msg.deleted is True
    msg2 = FakeMessage()
    sink2 = DiscordSink(FakeBot(FakeChannel(msg2)))
    sink2.apply(_discord_result("none"))
    sink2.apply(_result("warn"))  # bluesky result ignored
    assert msg2.replies == [] and msg2.deleted is False and sink2.performed == []
