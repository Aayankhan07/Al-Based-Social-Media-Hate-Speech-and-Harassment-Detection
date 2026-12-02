"""Audit record construction (stage 8). Every decision, automated or human, becomes one AuditRecord."""

from __future__ import annotations

import hashlib
import uuid

from hhd.config import Settings
from hhd.schemas import AuditRecord, ModerationResult, PostRecord, ReviewDecision


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def content_ref(post: PostRecord) -> str:
    return _hash(post.uri or post.post_id)


def make_audit(
    result_or_review: ModerationResult | ReviewDecision,
    settings: Settings,
    automated: bool,
    reviewer_id: str | None = None,
    post: PostRecord | None = None,
) -> AuditRecord:
    """Build an AuditRecord from a system result or a human review.

    For a ReviewDecision the originating post is not carried on the model; pass
    `post` when available. Without it the record falls back to platform
    "dataset" and a content_ref hashed from the post_id.
    """
    if isinstance(result_or_review, ModerationResult):
        result = result_or_review
        post = post or result.post
        decision = result.system_decision
        model_version = result.score.model_version or settings.model_version
        policy_version = (result.reasoner.policy_version if result.reasoner else None) or settings.policy_version
        reviewer = reviewer_id
    else:
        review = result_or_review
        decision = review.decision
        model_version = settings.model_version
        policy_version = settings.policy_version
        reviewer = reviewer_id or review.reviewer_id

    if post is not None:
        post_id, platform, ref = post.post_id, post.platform, content_ref(post)
    else:
        post_id = result_or_review.post_id
        platform, ref = "dataset", _hash(post_id)

    return AuditRecord(
        audit_id=uuid.uuid4().hex,
        post_id=post_id,
        platform=platform,
        content_ref=ref,
        decision=decision,
        ground={"basis": "terms", "policy_clause": decision.policy_clause, "policy_version": policy_version},
        automated=automated,
        automated_detection=True,
        model_version=model_version,
        policy_version=policy_version,
        reviewer_id=reviewer,
    )


__all__ = ["make_audit", "content_ref"]
