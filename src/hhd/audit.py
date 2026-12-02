"""Audit record construction (stage 8). Every decision, automated or human, becomes one AuditRecord.

Each record is a self-contained statement of reasons shaped after DSA Article
17(3): the restriction and its scope and duration (a), the facts and
circumstances (b), the automated means used (c), the contractual ground with an
explanation (e; the project has no legal ground (d), so ``legal_ground`` is
always null), and the redress options (f). ``hhd.audit_export`` checks every
exported record for these fields. The hash chain (``prev_hash``,
``record_hash``) is filled in by ``Repo.append_audit``.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from hhd.actions.labels import restriction_for
from hhd.config import Settings
from hhd.schemas import Appeal, AuditRecord, Decision, ModerationResult, PostRecord, ReviewDecision, utcnow

REDRESS_OPTIONS: tuple[str, ...] = (
    "internal_appeal",
    "labeler_report",
    "out_of_court_dispute_settlement",
    "judicial_redress",
)
APPEAL_WINDOW_DAYS = 30


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def content_ref(post: PostRecord) -> str:
    return _hash(post.uri or post.post_id)


def record_digest(record: AuditRecord) -> str:
    """sha256 over the canonical JSON of a record, excluding ``record_hash`` itself."""
    payload = record.model_dump(mode="json", exclude={"record_hash"})
    return _hash(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _redress_text(settings: Settings) -> str:
    return (
        f"The author can appeal within {APPEAL_WINDOW_DAYS} days at {settings.appeal_url}; a different reviewer decides within "
        "seven days. Subscribers can also report the label to the labeler account; out-of-court dispute "
        "settlement and judicial redress remain available."
    )


def _explanation(decision: Decision, rationale: str | None) -> str:
    if decision.category == "none":
        return "No clause of the moderation policy was breached; no restriction applied."
    if rationale:
        return rationale
    return f"Content matched clause {decision.policy_clause} ({decision.category}, severity {decision.severity})."


def _facts(post: PostRecord | None, result: ModerationResult | None, decision: Decision, extra: dict[str, Any]) -> dict:
    facts: dict[str, Any] = {}
    if post is not None:
        facts["content_ref"] = content_ref(post)
        facts["thread_ref"] = _hash(post.reply_root) if post.reply_root else None
        facts["is_reply"] = post.reply_parent is not None
    if result is not None:
        facts["band"] = result.router.band
        facts["router_score"] = round(result.router.score, 4)
        facts["aggregator_signals"] = [f"{s.signal}:{s.level}" for s in result.signals]
        if result.router.reason:
            facts["router_reason"] = result.router.reason
    facts.update(extra)
    who = extra.get("decided_by_text", "the system")
    signals = facts.get("aggregator_signals") or []
    facts["summary"] = (
        f"{who} assessed the {'reply' if facts.get('is_reply') else 'post'} and recorded "
        f"{decision.category} (severity {decision.severity}) under clause {decision.policy_clause}"
        + (f", with thread signals {', '.join(signals)}" if signals else "")
        + "."
    )
    facts.pop("decided_by_text", None)
    return facts


def make_audit(
    result_or_review: ModerationResult | ReviewDecision,
    settings: Settings,
    automated: bool,
    reviewer_id: str | None = None,
    post: PostRecord | None = None,
    *,
    result: ModerationResult | None = None,
    source: str = "own_initiative",
    supersedes: str | None = None,
    decided_by: str | None = None,
    extra_facts: dict[str, Any] | None = None,
) -> AuditRecord:
    """Build an AuditRecord from a system result or a human review.

    For a ReviewDecision pass ``result`` (the system result it reviews) so the
    record carries the facts and the post; without it the record falls back to
    platform "dataset" and a content_ref hashed from the post_id.
    """
    now = utcnow()
    rationale: str | None = None
    if isinstance(result_or_review, ModerationResult):
        result = result_or_review
        post = post or result.post
        decision = result.system_decision
        model_version = result.score.model_version or settings.model_version
        policy_version = (result.reasoner.policy_version if result.reasoner else None) or settings.policy_version
        reviewer = reviewer_id
        rationale = result.reasoner.rationale if result.reasoner else None
        who = decided_by or ("policy_reasoner" if result.reasoner is not None else "fast_tier")
        automation: dict[str, Any] = {
            "fast_tier_model": result.score.model_version,
            "band": result.router.band,
            "router_score": round(result.router.score, 4),
            "confidence": decision.confidence,
        }
        if result.reasoner is not None:
            automation.update(
                reasoner_provider=result.reasoner.provider,
                reasoner_model=result.reasoner.model,
                reasoner_confidence=result.reasoner.confidence,
            )
    else:
        review = result_or_review
        decision = review.decision
        if result is not None:
            post = post or result.post
        model_version = (result.score.model_version if result is not None else None) or settings.model_version
        policy_version = settings.policy_version
        reviewer = reviewer_id or review.reviewer_id
        rationale = review.note or None
        who = decided_by or "reviewer"
        automation = {
            "detected_by_automated_means": True,
            "system_action": result.system_decision.action if result is not None else None,
            "human_decision": True,
        }

    if post is not None:
        post_id, platform, ref = post.post_id, post.platform, content_ref(post)
    else:
        post_id = result_or_review.post_id
        platform, ref = "dataset", _hash(post_id)

    restriction, duration = restriction_for(decision, platform, settings.discord_strict_action)
    timestamps: dict[str, Any] = {"decided": now.isoformat()}
    if post is not None:
        timestamps["content_created"] = post.created_at.isoformat()
    facts = _facts(post, result, decision, {"decided_by_text": who.replace("_", " "), **(extra_facts or {})})

    return AuditRecord(
        audit_id=uuid.uuid4().hex,
        post_id=post_id,
        platform=platform,
        content_ref=ref,
        decision=decision,
        ground={
            "basis": "terms",
            "policy_clause": decision.policy_clause,
            "policy_version": policy_version,
            "explanation": _explanation(decision, rationale),
            "legal_ground": None,
        },
        automated=automated,
        automated_detection=True,
        redress=_redress_text(settings),
        model_version=model_version,
        policy_version=policy_version,
        reviewer_id=reviewer,
        created_at=now,
        decided_by=who,  # type: ignore[arg-type]
        restriction=restriction,
        restriction_duration=duration,
        territorial_scope=settings.territorial_scope,
        source=source,  # type: ignore[arg-type]
        facts=facts,
        automation_detail=automation,
        redress_options=list(REDRESS_OPTIONS),
        appeal_url=settings.appeal_url,
        timestamps=timestamps,
        supersedes=supersedes,
    )


def make_appeal_audit(
    appeal: Appeal,
    result: ModerationResult,
    settings: Settings,
    corrected: Decision,
    supersedes: str | None = None,
) -> AuditRecord:
    """Audit record for an appeal outcome (policy A4): a human decision, source ``appeal``."""
    review = ReviewDecision(
        post_id=appeal.post_id,
        reviewer_id=appeal.resolver_id or "unknown",
        decision=corrected,
        note=f"Appeal {appeal.status}.",
    )
    record = make_audit(
        review,
        settings,
        automated=False,
        result=result,
        source="appeal",
        supersedes=supersedes,
        decided_by="appeal_reviewer",
        extra_facts={"appeal_outcome": appeal.status},
    )
    ts = dict(record.timestamps)
    ts["appealed"] = appeal.created_at.isoformat()
    if appeal.resolved_at is not None:
        ts["resolved"] = appeal.resolved_at.isoformat()
    return record.model_copy(update={"timestamps": ts})


__all__ = ["make_audit", "make_appeal_audit", "content_ref", "record_digest", "REDRESS_OPTIONS"]
