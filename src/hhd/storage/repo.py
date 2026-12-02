"""Repository over the storage tables. Pydantic in and out."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from hhd.schemas import Appeal, AuditRecord, ModerationResult, ReviewDecision, utcnow
from hhd.storage.db import (
    AppealRow,
    AuditRow,
    FlaggedEventRow,
    PostRow,
    ResultRow,
    ReviewRow,
    ScoreRow,
    TrainingStoreRow,
)


def _utc(ts: datetime | None) -> datetime | None:
    if ts is None:
        return None
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


class Repo:
    def __init__(self, engine: Engine):
        self.engine = engine

    def _session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    # -- results -----------------------------------------------------------

    def save_result(self, result: ModerationResult) -> None:
        post, score, dec = result.post, result.score, result.system_decision
        with self._session() as s, s.begin():
            s.merge(
                PostRow(
                    post_id=post.post_id,
                    platform=post.platform,
                    author_id=post.author_id,
                    created_at=post.created_at,
                    payload=post.model_dump(mode="json"),
                )
            )
            s.merge(
                ScoreRow(
                    post_id=post.post_id,
                    model_version=score.model_version,
                    risk=score.risk,
                    payload=score.model_dump(mode="json"),
                )
            )
            s.merge(
                ResultRow(
                    post_id=post.post_id,
                    band=result.router.band,
                    action=dec.action,
                    category=dec.category,
                    severity=dec.severity,
                    needs_review=result.needs_review,
                    created_at=result.created_at,
                    payload=result.model_dump(mode="json"),
                )
            )

    def get_result(self, post_id: str) -> ModerationResult | None:
        with self._session() as s:
            row = s.get(ResultRow, post_id)
            return ModerationResult.model_validate(row.payload) if row else None

    def queue(self, limit: int = 50, offset: int = 0, min_severity: int = 0) -> list[ModerationResult]:
        reviewed = select(ReviewRow.post_id)
        stmt = (
            select(ResultRow)
            .where(ResultRow.needs_review.is_(True))
            .where(ResultRow.severity >= min_severity)
            .where(ResultRow.post_id.not_in(reviewed))
            .order_by(ResultRow.severity.desc(), ResultRow.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        with self._session() as s:
            return [ModerationResult.model_validate(r.payload) for r in s.scalars(stmt)]

    # -- reviews / training store -------------------------------------------

    def save_review(self, review: ReviewDecision) -> None:
        with self._session() as s, s.begin():
            s.merge(
                ReviewRow(
                    post_id=review.post_id,
                    reviewer_id=review.reviewer_id,
                    action=review.decision.action,
                    decided_at=review.decided_at,
                    payload=review.model_dump(mode="json"),
                )
            )
            result_row = s.get(ResultRow, review.post_id)
            post_row = s.get(PostRow, review.post_id)
            text = post_row.payload.get("text", "") if post_row else ""
            model_version = result_row.payload.get("score", {}).get("model_version") if result_row else None
            # A re-review replaces the earlier label instead of adding a second training row.
            s.execute(delete(TrainingStoreRow).where(TrainingStoreRow.post_id == review.post_id))
            s.add(
                TrainingStoreRow(
                    post_id=review.post_id,
                    text=text,
                    label=review.decision.model_dump(mode="json"),
                    provenance={
                        "source": "reviewer",
                        "reviewer_id": review.reviewer_id,
                        "note": review.note,
                        "system_action": result_row.action if result_row else None,
                        "model_version": model_version,
                        "decided_at": review.decided_at.isoformat(),
                    },
                    created_at=utcnow(),
                )
            )

    def get_review(self, post_id: str) -> ReviewDecision | None:
        with self._session() as s:
            row = s.get(ReviewRow, post_id)
            return ReviewDecision.model_validate(row.payload) if row else None

    def training_rows(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        stmt = select(TrainingStoreRow).order_by(TrainingStoreRow.id).offset(offset).limit(limit)
        with self._session() as s:
            return [
                {
                    "id": r.id,
                    "post_id": r.post_id,
                    "text": r.text,
                    "label": r.label,
                    "provenance": r.provenance,
                    "created_at": _utc(r.created_at),
                }
                for r in s.scalars(stmt)
            ]

    # -- appeals -------------------------------------------------------------

    def create_appeal(self, appeal: Appeal) -> Appeal:
        with self._session() as s, s.begin():
            s.merge(
                AppealRow(
                    post_id=appeal.post_id,
                    status=appeal.status,
                    created_at=appeal.created_at,
                    payload=appeal.model_dump(mode="json"),
                )
            )
        return appeal

    def resolve_appeal(self, post_id: str, status: str, resolver_id: str) -> Appeal | None:
        with self._session() as s, s.begin():
            row = s.get(AppealRow, post_id)
            if row is None:
                return None
            appeal = Appeal.model_validate(row.payload).model_copy(
                update={"status": status, "resolver_id": resolver_id, "resolved_at": utcnow()}
            )
            row.status = appeal.status
            row.payload = appeal.model_dump(mode="json")
            return appeal

    def list_appeals(self, status: str | None = None) -> list[Appeal]:
        stmt = select(AppealRow).order_by(AppealRow.created_at.desc())
        if status is not None:
            stmt = stmt.where(AppealRow.status == status)
        with self._session() as s:
            return [Appeal.model_validate(r.payload) for r in s.scalars(stmt)]

    # -- audit (append-only) -------------------------------------------------

    def append_audit(self, record: AuditRecord) -> None:
        with self._session() as s, s.begin():
            s.add(
                AuditRow(
                    audit_id=record.audit_id,
                    post_id=record.post_id,
                    created_at=record.created_at,
                    payload=record.model_dump(mode="json"),
                )
            )

    def list_audit(self, limit: int = 100, offset: int = 0) -> list[AuditRecord]:
        stmt = select(AuditRow).order_by(AuditRow.seq.desc()).offset(offset).limit(limit)
        with self._session() as s:
            return [AuditRecord.model_validate(r.payload) for r in s.scalars(stmt)]

    # -- flagged events (aggregator persistence) ------------------------------

    def add_flagged_event(self, author_id: str, target_id: str, post_id: str, ts: datetime) -> None:
        with self._session() as s, s.begin():
            s.merge(FlaggedEventRow(post_id=post_id, author_id=author_id, target_id=target_id, ts=ts))

    def flagged_events(self, since: datetime) -> list[dict[str, Any]]:
        stmt = select(FlaggedEventRow).where(FlaggedEventRow.ts >= since).order_by(FlaggedEventRow.ts)
        with self._session() as s:
            return [
                {"author_id": r.author_id, "target_id": r.target_id, "post_id": r.post_id, "ts": _utc(r.ts)}
                for r in s.scalars(stmt)
            ]

    # -- stats ---------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._session() as s:
            posts = s.scalar(select(func.count()).select_from(PostRow)) or 0
            flagged = s.scalar(select(func.count()).select_from(ResultRow).where(ResultRow.action != "none")) or 0
            escalated = s.scalar(select(func.count()).select_from(ResultRow).where(ResultRow.band == "escalate")) or 0
            auto_labelled = (
                s.scalar(select(func.count()).select_from(ResultRow).where(ResultRow.band == "auto_label")) or 0
            )
            passed = s.scalar(select(func.count()).select_from(ResultRow).where(ResultRow.band == "pass")) or 0
            awaiting = (
                s.scalar(
                    select(func.count())
                    .select_from(ResultRow)
                    .where(ResultRow.needs_review.is_(True))
                    .where(ResultRow.post_id.not_in(select(ReviewRow.post_id)))
                )
                or 0
            )
            reviewed = s.scalar(select(func.count()).select_from(ReviewRow)) or 0
            overturned = (
                s.scalar(
                    select(func.count())
                    .select_from(ReviewRow)
                    .join(ResultRow, ResultRow.post_id == ReviewRow.post_id)
                    .where(ReviewRow.action != ResultRow.action)
                )
                or 0
            )
            open_appeals = s.scalar(select(func.count()).select_from(AppealRow).where(AppealRow.status == "open")) or 0
        return {
            "posts": int(posts),
            "flagged": int(flagged),
            "escalated": int(escalated),
            "auto_labelled": int(auto_labelled),
            "passed": int(passed),
            "needs_review": int(awaiting),
            "reviewed": int(reviewed),
            "escalation_rate": (escalated / posts) if posts else 0.0,
            "overturn_rate": (overturned / reviewed) if reviewed else 0.0,
            "open_appeals": int(open_appeals),
        }


__all__ = ["Repo"]
