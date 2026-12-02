"""GET /queue, GET /results/{post_id}, POST /reviews."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query

from hhd.api.deps import get_audit_factory, get_repo, get_settings
from hhd.config import Settings
from hhd.schemas import AuditRecord, ModerationResult, ReviewDecision

router = APIRouter(tags=["queue"])


@router.get("/queue", response_model=list[ModerationResult])
def queue(
    repo: Annotated[Any, Depends(get_repo)],
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    min_severity: Annotated[int, Query(ge=0, le=3)] = 0,
) -> list[ModerationResult]:
    return repo.queue(limit=limit, offset=offset, min_severity=min_severity)


@router.get("/results/{post_id}", response_model=ModerationResult)
def get_result(post_id: str, repo: Annotated[Any, Depends(get_repo)]) -> ModerationResult:
    result = repo.get_result(post_id)
    if result is None:
        raise HTTPException(status_code=404, detail="result not found")
    return result


@router.post("/reviews", response_model=ReviewDecision, status_code=201)
def post_review(
    review: ReviewDecision,
    repo: Annotated[Any, Depends(get_repo)],
    settings: Annotated[Settings, Depends(get_settings)],
    make_audit: Annotated[Callable[..., AuditRecord], Depends(get_audit_factory)],
) -> ReviewDecision:
    if repo.get_result(review.post_id) is None:
        raise HTTPException(status_code=404, detail="result not found")
    repo.save_review(review)
    repo.append_audit(make_audit(review, settings, automated=False, reviewer_id=review.reviewer_id))
    return review
