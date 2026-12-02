"""GET /audit and GET /stats."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from hhd.api.deps import get_repo
from hhd.schemas import AuditRecord

router = APIRouter(tags=["audit"])


@router.get("/audit", response_model=list[AuditRecord])
def list_audit(
    repo: Annotated[Any, Depends(get_repo)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[AuditRecord]:
    return repo.list_audit(limit=limit, offset=offset)


@router.get("/stats")
def stats(repo: Annotated[Any, Depends(get_repo)]) -> dict[str, Any]:
    return dict(repo.stats())
