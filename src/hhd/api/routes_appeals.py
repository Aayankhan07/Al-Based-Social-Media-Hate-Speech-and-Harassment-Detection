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
    return repo.create_appeal(appeal) or appeal


@router.get("/appeals", response_model=list[Appeal])
def list_appeals(
    repo: Annotated[Any, Depends(get_repo)],
    status: Annotated[AppealStatus | None, Query()] = None,
) -> list[Appeal]:
    return repo.list_appeals(status)


@router.post("/appeals/{post_id}/resolve", response_model=Appeal)
def resolve_appeal(post_id: str, body: ResolveRequest, repo: Annotated[Any, Depends(get_repo)]) -> Appeal:
    appeal = repo.resolve_appeal(post_id, body.status, body.resolver_id)
    if appeal is None:
        raise HTTPException(status_code=404, detail="appeal not found")
    return appeal
