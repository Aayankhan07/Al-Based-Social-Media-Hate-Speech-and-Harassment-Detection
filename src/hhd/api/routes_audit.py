"""GET /audit, GET /audit/export, GET /audit/validate and GET /stats."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from hhd.api.deps import get_repo
from hhd.audit_export import to_csv, to_jsonl, validate_records, verify_chain
from hhd.schemas import AuditRecord

router = APIRouter(tags=["audit"])


@router.get("/audit", response_model=list[AuditRecord])
def list_audit(
    repo: Annotated[Any, Depends(get_repo)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[AuditRecord]:
    return repo.list_audit(limit=limit, offset=offset)


def _records(repo: Any, since: datetime | None, until: datetime | None) -> Iterator[AuditRecord]:
    iterate = getattr(repo, "iter_audit", None)
    if callable(iterate):
        yield from iterate(since=since, until=until)
        return
    # Fallback for repositories without streaming: newest-first listing, reversed.
    for rec in reversed(repo.list_audit(limit=100_000)):
        if (since is None or rec.created_at >= since) and (until is None or rec.created_at < until):
            yield rec


@router.get("/audit/export")
def export_audit(
    repo: Annotated[Any, Depends(get_repo)],
    format: Annotated[Literal["jsonl", "csv"], Query()] = "jsonl",
    since: Annotated[datetime | None, Query(description="ISO 8601; inclusive")] = None,
    until: Annotated[datetime | None, Query(description="ISO 8601; exclusive")] = None,
) -> StreamingResponse:
    """Every audit record in the window, in insertion order, as JSON Lines or CSV.
    Each record is a complete Article 17 statement of reasons (see /audit/validate)."""
    records = _records(repo, since, until)
    if format == "csv":
        return StreamingResponse(
            to_csv(records),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="audit.csv"'},
        )
    return StreamingResponse(
        to_jsonl(records),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="audit.jsonl"'},
    )


@router.get("/audit/validate")
def validate_audit(
    repo: Annotated[Any, Depends(get_repo)],
    since: Annotated[datetime | None, Query()] = None,
    until: Annotated[datetime | None, Query()] = None,
) -> dict[str, Any]:
    """Run the Article 17 validator and the hash-chain check over the export window."""
    rows = [r.model_dump(mode="json") for r in _records(repo, since, until)]
    summary = validate_records(rows)
    ok, checked, bad = verify_chain(rows) if rows else (False, 0, None)
    summary["invalid"] = summary["invalid"][:50]
    summary["chain"] = {"ok": ok, "checked": checked, "first_bad": bad}
    return summary


@router.get("/stats")
def stats(repo: Annotated[Any, Depends(get_repo)]) -> dict[str, Any]:
    return dict(repo.stats())
