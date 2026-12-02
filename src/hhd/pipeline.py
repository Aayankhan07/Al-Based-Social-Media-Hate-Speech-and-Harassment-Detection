"""Pipeline orchestration: stages 2 to 8 for one post.

Order in ``Pipeline.process``: normalise -> score -> route -> allow-list ->
reasoner (escalate only) -> aggregator (flagged only) -> R5/R6 override ->
decision via the action matrix -> save -> audit -> action sinks.

Every stage is injected so tests run with fakes; ``build_default_pipeline``
wires the real modules and imports them lazily.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

from hhd.actions.policy_matrix import decide, needs_review
from hhd.config import Settings
from hhd.schemas import (
    AggregatorSignal,
    AuditRecord,
    Band,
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
        self.allowlist: list[str] = []
        self._allowlist_re: re.Pattern[str] | None = None
        self.set_allowlist(list(allowlist or []))
        self.strength: Strength = "low"
        self.threshold_strict: float = settings.threshold_strict
        existing = getattr(router, "thresholds", None)
        # Snapshot of the configured rows so "low" strength restores them exactly.
        self._base_thresholds: dict[str, dict[str, float]] | None = (
            {g: dict(r) for g, r in existing.items()} if isinstance(existing, dict) else None
        )

    # -- knobs -------------------------------------------------------------

    def set_allowlist(self, keywords: list[str]) -> None:
        """Allow-list keywords match whole words only (case-insensitive), never substrings."""
        self.allowlist = [k.strip().lower() for k in keywords if k.strip()]
        if not self.allowlist:
            self._allowlist_re = None
            return
        alternatives = "|".join(re.escape(k) for k in sorted(self.allowlist, key=len, reverse=True))
        # \w lookarounds instead of \b so keywords that start or end with punctuation still match.
        self._allowlist_re = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)

    def set_strength(self, strength: Strength) -> None:
        """Low restores the configured thresholds. High caps every row (default and
        per-target overrides) at low <= 0.20 and high <= 0.85; it never loosens a row."""
        if strength not in ("low", "high"):
            raise ValueError(f"strength must be 'low' or 'high', got {strength!r}")
        self.strength = strength
        base = self._base_thresholds or {
            "default": {
                "low": self.settings.threshold_low,
                "high": self.settings.threshold_high,
                "strict": self.threshold_strict,
            }
        }
        thresholds: dict[str, dict[str, float]] = {}
        for group, row in base.items():
            new_row = dict(row)
            if strength == "high":
                for key in ("low", "high"):
                    if key in new_row or group == "default":
                        new_row[key] = min(new_row.get(key, 1.0), HIGH_STRENGTH_THRESHOLDS[key])
            thresholds[group] = new_row
        if hasattr(self.router, "thresholds"):
            self.router.thresholds = thresholds  # type: ignore[attr-defined]
        else:
            self.router = type(self.router)(self.settings, thresholds)  # type: ignore[call-arg]

    def effective_thresholds(self, target_group: str = "default") -> dict[str, float]:
        """Thresholds the router currently applies to ``target_group``."""
        row_fn = getattr(self.router, "row", None)
        if callable(row_fn):
            return dict(row_fn(target_group))
        rows: dict[str, dict[str, float]] = getattr(self.router, "thresholds", None) or {}
        return dict(rows.get("default", {}), **rows.get(target_group, {}))

    def _strict_threshold(self, target_group: str) -> float:
        strict_fn = getattr(self.router, "strict_threshold", None)
        if callable(strict_fn):
            return float(strict_fn(target_group))
        return self.threshold_strict

    # -- helpers -----------------------------------------------------------

    def _allowlisted(self, text: str) -> str | None:
        if self._allowlist_re is None or not text:
            return None
        m = self._allowlist_re.search(text)
        return m.group(0).lower() if m else None

    def _score(self, post: PostRecord) -> ScoreRecord:
        text = post.text_norm or post.text
        score = self.scorer.score_texts([text])[0]
        return score.model_copy(update={"post_id": post.post_id})

    @staticmethod
    def _target_id(post: PostRecord) -> str | None:
        """Who a flagged post is aimed at. Top-level posts have no target, and a reply
        to yourself targets nobody, so both return ``None`` and skip the aggregator."""
        target = post.parent_author_id or post.reply_root
        if not target or target == post.author_id:
            return None
        return target

    def _signals(self, post: PostRecord) -> list[AggregatorSignal]:
        target_id = self._target_id(post)
        if target_id is None:
            return []
        ts = post.created_at or utcnow()
        persist = getattr(self.repo, "add_flagged_event", None)
        if callable(persist):
            try:
                persist(post.author_id, target_id, post.post_id, ts)
            except Exception:  # persistence failure must not block a decision
                log.exception("could not persist flagged event for post %s", post.post_id)
        try:
            return list(self.aggregator.add_flagged(post, target_id=target_id, ts=ts))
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

        router_decision = self.router.route(score)
        router_decision = router_decision.model_copy(update={"post_id": post.post_id})
        kw = self._allowlisted(post.text) or self._allowlisted(post.text_norm or "")
        if kw is not None and router_decision.band != "pass":
            # An allow-listed term softens the band by one step but never skips review:
            # escalate -> pass, auto_label -> escalate (reasoner plus human queue).
            new_band: Band = "pass" if router_decision.band == "escalate" else "escalate"
            router_decision = router_decision.model_copy(
                update={"band": new_band, "reason": f"allowlist:{kw} ({router_decision.reason})"}
            )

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
        strict = self._strict_threshold(score.top_target)
        strict_met = score.risk >= strict and (reasoner_out is None or reasoner_out.confidence >= strict)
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
    repo = Repo(init_db(settings.database_url))
    if settings.labeler_token:
        # The repo records which labels are live per URI so overturns negate exactly those.
        sinks.append(LabelerClient(settings.labeler_url, settings.labeler_token, state=repo))
    aggregator = HarassmentAggregator(settings)
    # Rebuild aggregator state from persisted flagged events so a restart keeps history.
    lookback = max(timedelta(days=settings.repeat_window_days), timedelta(hours=settings.pile_on_window_hours))
    restored = aggregator.load_from_rows(repo.flagged_events(since=utcnow() - lookback))
    if restored:
        log.info("aggregator restored %d flagged events", restored)
    return Pipeline(
        settings=settings,
        scorer=get_scorer(settings),
        router=Router(settings, None),
        reasoner=PolicyReasoner(settings),
        aggregator=aggregator,
        repo=repo,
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
