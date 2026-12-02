"""POST /appeals, GET /appeals, POST /appeals/{post_id}/resolve."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from hhd.api.deps import get_repo
from hhd.schemas import Appeal

router = APIRouter(tags=["appeals"])

AppealStatus = Literal["open", "upheld", "overturned"]


class ResolveRequest(BaseModel):
    status: Literal["upheld", "overturned"]
    resolver_id: str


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


@router.post("/appeals/{post_id}/resolve", response_model=Appeal)
def resolve_appeal(post_id: str, body: ResolveRequest, repo: Annotated[Any, Depends(get_repo)]) -> Appeal:
    open_appeal = next((a for a in repo.list_appeals("open") if a.post_id == post_id), None)
    if open_appeal is None:
        if any(a.post_id == post_id for a in repo.list_appeals(None)):
            raise HTTPException(status_code=409, detail="appeal already resolved")
        raise HTTPException(status_code=404, detail="appeal not found")
    appeal = repo.resolve_appeal(post_id, body.status, body.resolver_id)
    if appeal is None:
        raise HTTPException(status_code=404, detail="appeal not found")
    return appeal
