"""POST /appeals, GET /appeals, POST /appeals/{post_id}/resolve."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from hhd.actions.review_actions import apply_human_decision
from hhd.api.deps import get_labeler, get_repo, get_settings
from hhd.audit import make_appeal_audit
from hhd.config import Settings
from hhd.schemas import Appeal, Decision, utcnow

router = APIRouter(tags=["appeals"])

AppealStatus = Literal["open", "upheld", "overturned"]


class ResolveRequest(BaseModel):
    status: Literal["upheld", "overturned"]
    resolver_id: str
    note: str = ""


OVERTURNED = Decision(action="none", category="none", severity=0, policy_clause="none", confidence=1.0)


@router.post("/appeals", response_model=Appeal, status_code=201)
def create_appeal(appeal: Appeal, repo: Annotated[Any, Depends(get_repo)]) -> Appeal:
    if repo.get_result(appeal.post_id) is None:
        raise HTTPException(status_code=404, detail="no moderation result for this post")
    existing = next((a for a in repo.list_appeals("open") if a.post_id == appeal.post_id), None)
    if existing is not None:
        raise HTTPException(status_code=409, detail="an open appeal already exists for this post")
    # New appeals always start open; clients cannot pre-resolve them.
    fresh = appeal.model_copy(update={"status": "open", "resolved_at": None, "resolver_id": None})
    return repo.create_appeal(fresh) or fresh


@router.get("/appeals", response_model=list[Appeal])
def list_appeals(
    repo: Annotated[Any, Depends(get_repo)],
    status: Annotated[AppealStatus | None, Query()] = None,
) -> list[Appeal]:
    return repo.list_appeals(status)


@router.post("/appeals/{post_id:path}/resolve", response_model=Appeal)
def resolve_appeal(
    post_id: str,
    body: ResolveRequest,
    repo: Annotated[Any, Depends(get_repo)],
    settings: Annotated[Settings, Depends(get_settings)],
    labeler: Annotated[Any, Depends(get_labeler)],
) -> Appeal:
    """Resolve an appeal (policy section 11): a different reviewer decides (A2); an
    overturn negates the labels (A3); the outcome is written back to the training
    store (A3) and recorded in the audit log (A4)."""
    open_appeal = next((a for a in repo.list_appeals("open") if a.post_id == post_id), None)
    if open_appeal is None:
        if any(a.post_id == post_id for a in repo.list_appeals(None)):
            raise HTTPException(status_code=409, detail="appeal already resolved")
        raise HTTPException(status_code=404, detail="appeal not found")
    get_review = getattr(repo, "get_review", None)
    prior = get_review(post_id) if callable(get_review) else None
    if prior is not None and prior.reviewer_id == body.resolver_id:
        raise HTTPException(status_code=409, detail="the reviewer who decided the post cannot decide its appeal")
    appeal = repo.resolve_appeal(post_id, body.status, body.resolver_id)
    if appeal is None:
        raise HTTPException(status_code=404, detail="appeal not found")

    result = repo.get_result(post_id)
    if result is not None:
        standing = prior.decision if prior is not None else result.system_decision
        final = OVERTURNED if body.status == "overturned" else standing
        history = getattr(repo, "audit_for_post", None)
        earlier = history(post_id) if callable(history) else []
        record = make_appeal_audit(
            appeal, result, settings, final, supersedes=earlier[-1].audit_id if earlier else None
        )
        if body.note:
            record = record.model_copy(update={"facts": {**record.facts, "resolver_note": body.note}})
        repo.append_audit(record)
        if body.status == "overturned" or prior is None:
            apply_human_decision(result, final, labeler)
        write_back = getattr(repo, "write_training_label", None)
        if callable(write_back):
            write_back(
                post_id,
                final,
                {
                    "source": f"appeal_{body.status}",
                    "reviewer_id": body.resolver_id,
                    "note": body.note,
                    "system_action": result.system_decision.action,
                    "model_version": result.score.model_version,
                    "decided_at": utcnow().isoformat(),
                },
            )
    return appeal
