"""POST /ingest, POST /ingest/delete, GET /ingest/gaps and GET /threads.

``/ingest`` is what the live consumers call when they run as separate processes
(``hhd ingest jetstream --via-api``, the Discord bot): it goes through the same
``IngestService`` as in-process replay, so de-duplication, tombstones and thread
context behave identically.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from hhd.api.deps import get_ingest_service, get_repo
from hhd.schemas import ModerationResult, PostRecord

router = APIRouter(tags=["ingest"])


class IngestRequest(BaseModel):
    post: PostRecord


class IngestResponse(BaseModel):
    status: str
    post_id: str
    duplicate_of: str | None = None
    had_parent_context: bool = False
    result: ModerationResult | None = None


class DeleteRequest(BaseModel):
    uri: str


@router.post("/ingest", response_model=IngestResponse)
def ingest(body: IngestRequest, service: Annotated[Any, Depends(get_ingest_service)]) -> IngestResponse:
    out = service.handle(body.post)
    return IngestResponse(
        status=out.status,
        post_id=out.post_id,
        duplicate_of=out.duplicate_of,
        had_parent_context=out.had_parent_context,
        result=out.result,
    )


@router.post("/ingest/delete")
def ingest_delete(body: DeleteRequest, service: Annotated[Any, Depends(get_ingest_service)]) -> dict[str, Any]:
    return {"uri_deleted": True, "removed": service.delete(body.uri)}


@router.get("/ingest/gaps")
def ingest_gaps(repo: Annotated[Any, Depends(get_repo)]) -> list[dict[str, Any]]:
    gaps = getattr(repo, "gaps", None)
    return list(gaps()) if callable(gaps) else []


@router.get("/threads", response_model=list[PostRecord])
def thread(
    repo: Annotated[Any, Depends(get_repo)],
    root: Annotated[str, Query(min_length=1, description="URI of the thread root")],
) -> list[PostRecord]:
    """The stored thread under ``root``, rebuilt from reply references (FR-02)."""
    fn = getattr(repo, "thread", None)
    if not callable(fn):
        raise HTTPException(status_code=501, detail="thread view needs the SQL repository")
    return list(fn(root))
