"""Pipeline orchestration: stages 2 to 8 for one post.

Order in ``Pipeline.process``: normalise -> score -> allow-list -> route ->
reasoner (escalate only) -> aggregator (flagged only) -> R5/R6 override ->
decision via the action matrix -> save -> audit -> action sinks.

Every stage is injected so tests run with fakes; ``build_default_pipeline``
wires the real modules and imports them lazily.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal, Protocol

from hhd.actions.policy_matrix import decide, needs_review
from hhd.config import Settings
from hhd.schemas import (
    AggregatorSignal,
    AuditRecord,
    Category,
    Decision,
    ModerationResult,
    PostRecord,
    ReasonerOutput,
    RouterDecision,
    Scorer,
    ScoreRecord,
    SignalName,
    utcnow,
)

log = logging.getLogger(__name__)

Strength = Literal["low", "high"]
HIGH_STRENGTH_THRESHOLDS: dict[str, float] = {"low": 0.20, "high": 0.85}


class ActionSink(Protocol):
    def apply(self, result: ModerationResult) -> None: ...


class RouterLike(Protocol):
    def route(self, score: ScoreRecord) -> RouterDecision: ...


class ReasonerLike(Protocol):
    def judge(
        self,
        post: PostRecord,
        score: ScoreRecord,
        parent_text: str | None = None,
        thread_summary: str | None = None,
    ) -> ReasonerOutput: ...


class AggregatorLike(Protocol):
    def add_flagged(self, post: PostRecord, target_id: str, ts: datetime) -> list[AggregatorSignal]: ...


class RepoLike(Protocol):
    def save_result(self, result: ModerationResult) -> Any: ...

    def append_audit(self, record: AuditRecord) -> Any: ...


Normaliser = Callable[[PostRecord], PostRecord]
AuditFactory = Callable[..., AuditRecord]


def _default_normaliser(post: PostRecord) -> PostRecord:
    from hhd.normalise.text import normalise_post

    return normalise_post(post)


def _default_audit(result: ModerationResult, settings: Settings, automated: bool) -> AuditRecord:
    from hhd.audit import make_audit

    return make_audit(result, settings, automated=automated)


def _argmax_severity(score: ScoreRecord) -> int:
    if not score.severity:
        return 0
    key = max(score.severity.items(), key=lambda kv: kv[1])[0]
    try:
        return int(key)
    except ValueError:
        return 0


_HARASS_CLAUSE = {
    "insult": "R1",
    "threat": "R2",
    "sexual_harassment": "R3",
    "identity_attack": "R4",
}


def decision_from_score(score: ScoreRecord) -> Decision:
    """Fast-tier-only decision used for ``auto_label`` posts (no reasoner call)."""
    hate = score.hate3.get("hate", 0.0)
    harass_top = max(score.harass_type.items(), key=lambda kv: kv[1], default=("insult", 0.0))
    if hate >= harass_top[1]:
        category: Category = "hate"
        clause = "H1"
    else:
        category = "harassment"
        clause = _HARASS_CLAUSE.get(harass_top[0], "R1")
    severity = _argmax_severity(score)
    top = score.top_target
    return Decision(
        category=category,
        target=[top] if top != "none" else [],
        severity=severity,
        policy_clause=clause,
        confidence=min(1.0, max(0.0, score.risk)),
    )


def decision_from_reasoner(out: ReasonerOutput) -> Decision:
    category: Category = out.category if out.violation or out.category == "offensive" else "none"
    return Decision(
        category=category,
        target=list(out.target),
        severity=out.severity if category != "none" else 0,
        policy_clause=out.policy_clause,
        confidence=out.confidence,
    )


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        scorer: Scorer,
        router: RouterLike,
        reasoner: ReasonerLike,
        aggregator: AggregatorLike,
        repo: RepoLike,
        actions: list[ActionSink] | None = None,
        normaliser: Normaliser | None = None,
        audit_factory: AuditFactory | None = None,
        allowlist: list[str] | None = None,
    ) -> None:
        self.settings = settings
        self.scorer = scorer
        self.router = router
        self.reasoner = reasoner
        self.aggregator = aggregator
        self.repo = repo
        self.actions: list[ActionSink] = list(actions or [])
        self.normaliser: Normaliser = normaliser or _default_normaliser
        self.audit_factory: AuditFactory = audit_factory or _default_audit
        self.allowlist: list[str] = [k.lower() for k in (allowlist or []) if k.strip()]
        self.strength: Strength = "low"
        self.threshold_strict: float = settings.threshold_strict

    # -- knobs -------------------------------------------------------------

    def set_allowlist(self, keywords: list[str]) -> None:
        self.allowlist = [k.strip().lower() for k in keywords if k.strip()]

    def set_strength(self, strength: Strength) -> None:
        """Low keeps the configured thresholds; High lowers low->0.20 and high->0.85."""
        if strength not in ("low", "high"):
            raise ValueError(f"strength must be 'low' or 'high', got {strength!r}")
        self.strength = strength
        if strength == "high":
            default = {
                "low": HIGH_STRENGTH_THRESHOLDS["low"],
                "high": HIGH_STRENGTH_THRESHOLDS["high"],
                "strict": self.threshold_strict,
            }
        else:
            default = {
                "low": self.settings.threshold_low,
                "high": self.settings.threshold_high,
                "strict": self.threshold_strict,
            }
        existing = getattr(self.router, "thresholds", None)
        thresholds: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
        thresholds["default"] = default
        if hasattr(self.router, "thresholds"):
            self.router.thresholds = thresholds  # type: ignore[attr-defined]
        else:
            self.router = type(self.router)(self.settings, thresholds)  # type: ignore[call-arg]

    # -- helpers -----------------------------------------------------------

    def _allowlisted(self, text: str) -> str | None:
        low = text.lower()
        for kw in self.allowlist:
            if kw in low:
                return kw
        return None

    def _score(self, post: PostRecord) -> ScoreRecord:
        text = post.text_norm or post.text
        score = self.scorer.score_texts([text])[0]
        return score.model_copy(update={"post_id": post.post_id})

    def _signals(self, post: PostRecord) -> list[AggregatorSignal]:
        target_id = post.parent_author_id or post.reply_root or "unknown"
        try:
            return list(self.aggregator.add_flagged(post, target_id=target_id, ts=post.created_at or utcnow()))
        except Exception:  # aggregator failure must not block a decision
            log.exception("aggregator failed for post %s", post.post_id)
            return []

    @staticmethod
    def _apply_signal_override(decision: Decision, signals: list[AggregatorSignal]) -> Decision:
        alerts = [s for s in signals if s.level == "alert"]
        if not alerts:
            return decision
        if any(s.signal == SignalName.repeat_targeting for s in alerts):
            return decision.model_copy(
                update={"category": "harassment", "severity": 3, "policy_clause": "R6"}
            )
        return decision.model_copy(
            update={"category": "harassment", "severity": max(decision.severity, 2), "policy_clause": "R5"}
        )

    # -- main --------------------------------------------------------------

    def process(self, post: PostRecord, parent_text: str | None = None) -> ModerationResult:
        post = self.normaliser(post)
        score = self._score(post)

        kw = self._allowlisted(post.text_norm or post.text)
        if kw is not None:
            router_decision = RouterDecision(
                post_id=post.post_id,
                band="pass",
                score=score.risk,
                threshold_low=self.settings.threshold_low,
                threshold_high=self.settings.threshold_high,
                target_group=score.top_target,
                reason=f"allowlist:{kw}",
            )
        else:
            router_decision = self.router.route(score)
            router_decision = router_decision.model_copy(update={"post_id": post.post_id})

        reasoner_out: ReasonerOutput | None = None
        if router_decision.band == "escalate":
            reasoner_out = self.reasoner.judge(post, score, parent_text=parent_text)
            decision = decision_from_reasoner(reasoner_out)
        elif router_decision.band == "auto_label":
            decision = decision_from_score(score)
        else:
            decision = Decision()

        signals: list[AggregatorSignal] = []
        if decision.category != "none":
            signals = self._signals(post)
            decision = self._apply_signal_override(decision, signals)

        has_alert = any(s.level == "alert" for s in signals)
        strict_met = score.risk >= self.threshold_strict and (
            reasoner_out is None or reasoner_out.confidence >= self.threshold_strict
        )
        action = decide(decision.category, decision.severity, post.platform, router_decision.band, strict_met)
        decision = decision.model_copy(update={"action": action})
        review = needs_review(
            decision.category,
            decision.severity,
            router_decision.band,
            action,
            policy_clause=decision.policy_clause,
            confidence=decision.confidence if decision.category != "none" else 1.0,
            has_signals=has_alert,
        )

        result = ModerationResult(
            post=post,
            score=score,
            router=router_decision,
            reasoner=reasoner_out,
            signals=signals,
            system_decision=decision,
            needs_review=review,
        )

        self.repo.save_result(result)
        self.repo.append_audit(self.audit_factory(result, self.settings, automated=True))
        for sink in self.actions:
            try:
                sink.apply(result)
            except Exception:
                log.exception("action sink %s failed for post %s", type(sink).__name__, post.post_id)
        return result


def build_default_pipeline(settings: Settings, actions: list[ActionSink] | None = None) -> Pipeline:
    """Wire the real stages. Imports are lazy so unit tests never need them."""
    from hhd.actions.labeler_client import LabelerClient
    from hhd.aggregate.aggregator import HarassmentAggregator
    from hhd.models.fast_tier import get_scorer
    from hhd.reasoner.reasoner import PolicyReasoner
    from hhd.router import Router
    from hhd.storage.db import init_db
    from hhd.storage.repo import Repo

    sinks: list[ActionSink] = list(actions or [])
    if settings.labeler_token:
        sinks.append(LabelerClient(settings.labeler_url, settings.labeler_token))
    engine = init_db(settings.database_url)
    return Pipeline(
        settings=settings,
        scorer=get_scorer(settings),
        router=Router(settings, None),
        reasoner=PolicyReasoner(settings),
        aggregator=HarassmentAggregator(settings),
        repo=Repo(engine),
        actions=sinks,
    )


__all__ = [
    "ActionSink",
    "Pipeline",
    "build_default_pipeline",
    "decision_from_score",
    "decision_from_reasoner",
    "HIGH_STRENGTH_THRESHOLDS",
]
