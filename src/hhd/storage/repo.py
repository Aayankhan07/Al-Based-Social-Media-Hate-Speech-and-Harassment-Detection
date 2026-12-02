"""Repository over the storage tables. Pydantic in and out."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import delete, func, or_, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from hhd.schemas import Appeal, AuditRecord, Decision, ModerationResult, PostRecord, ReviewDecision, utcnow
from hhd.storage.db import (
    AppealRow,
    AuditRow,
    DedupeRow,
    FlaggedEventRow,
    IngestGapRow,
    LabelStateRow,
    PostRow,
    ResultRow,
    ReviewerActivityRow,
    ReviewRow,
    ScoreRow,
    ThreadEdgeRow,
    TombstoneRow,
    TrainingStoreRow,
    triage_fields,
)

QueueOrder = Literal["triage", "recent", "interleaved"]


def interleave(high: list[Any], low: list[Any], high_run: int = 2, low_run: int = 1) -> list[Any]:
    """2 high, 1 low, repeating; when one group runs out the rest of the other follows."""
    out: list[Any] = []
    h = lo = 0
    while h < len(high) or lo < len(low):
        out.extend(high[h : h + high_run])
        h += high_run
        out.extend(low[lo : lo + low_run])
        lo += low_run
    return out
SESSION_ITEM_CAP = 150
SESSION_MINUTE_CAP = 45
BREAK_MINUTES = 15
DAILY_SESSION_CAP = 2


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
            if post.reply_root or post.reply_parent:
                s.merge(
                    ThreadEdgeRow(
                        post_id=post.post_id,
                        root_id=post.reply_root or post.reply_parent or post.post_id,
                        parent_id=post.reply_parent,
                        created_at=post.created_at,
                    )
                )
            payload = result.model_dump(mode="json")
            s.merge(
                ResultRow(
                    post_id=post.post_id,
                    band=result.router.band,
                    action=dec.action,
                    category=dec.category,
                    severity=dec.severity,
                    needs_review=result.needs_review,
                    created_at=result.created_at,
                    payload=payload,
                    **triage_fields(payload),
                )
            )

    def get_result(self, post_id: str) -> ModerationResult | None:
        with self._session() as s:
            row = s.get(ResultRow, post_id)
            return ModerationResult.model_validate(row.payload) if row else None

    def queue(
        self,
        limit: int = 50,
        offset: int = 0,
        min_severity: int = 0,
        order: QueueOrder = "triage",
        signal: str | None = None,
    ) -> list[ModerationResult]:
        """Unreviewed items awaiting a human.

        ``triage`` (default): severity desc, alert-level harassment signal first, more distinct
        signal authors first, higher risk first, then oldest first. ``recent``: severity desc,
        newest first (the Phase 3 order). ``interleaved``: the full triage order split into a
        high group (severity >= 2 or an alert-level signal) and a low group, merged 2 high then
        1 low (ethics section 10); the merge runs over the whole queue before the page is cut,
        so pages are stable. ``signal`` keeps items carrying that signal at any level."""
        reviewed = select(ReviewRow.post_id)
        stmt = (
            select(ResultRow)
            .where(ResultRow.needs_review.is_(True))
            .where(ResultRow.severity >= min_severity)
            .where(ResultRow.post_id.not_in(reviewed))
        )
        if signal is not None:
            stmt = stmt.where(ResultRow.signal_kinds.contains(f",{signal},"))
        if order == "interleaved":
            return self._interleaved(stmt, limit, offset)
        if order == "recent":
            stmt = stmt.order_by(ResultRow.severity.desc(), ResultRow.created_at.desc())
        else:
            stmt = stmt.order_by(
                ResultRow.severity.desc(),
                ResultRow.has_signal_alert.desc(),
                ResultRow.signal_authors.desc(),
                ResultRow.risk.desc(),
                ResultRow.created_at.asc(),
                ResultRow.post_id.asc(),
            )
        stmt = stmt.offset(offset).limit(limit)
        with self._session() as s:
            return [ModerationResult.model_validate(r.payload) for r in s.scalars(stmt)]

    @staticmethod
    def _triage_order(stmt: Any) -> Any:
        return stmt.order_by(
            ResultRow.severity.desc(),
            ResultRow.has_signal_alert.desc(),
            ResultRow.signal_authors.desc(),
            ResultRow.risk.desc(),
            ResultRow.created_at.asc(),
            ResultRow.post_id.asc(),
        )

    def _interleaved(self, stmt: Any, limit: int, offset: int) -> list[ModerationResult]:
        keys = self._triage_order(
            stmt.with_only_columns(ResultRow.post_id, ResultRow.severity, ResultRow.has_signal_alert)
        )
        with self._session() as s:
            rows = s.execute(keys).all()
            high = [pid for pid, sev, alert in rows if sev >= 2 or alert]
            low = [pid for pid, sev, alert in rows if not (sev >= 2 or alert)]
            page = interleave(high, low)[offset : offset + limit]
            if not page:
                return []
            by_id = {r.post_id: r.payload for r in s.scalars(select(ResultRow).where(ResultRow.post_id.in_(page)))}
        return [ModerationResult.model_validate(by_id[pid]) for pid in page if pid in by_id]

    def queue_count(self, min_severity: int = 0, signal: str | None = None) -> int:
        stmt = (
            select(func.count())
            .select_from(ResultRow)
            .where(ResultRow.needs_review.is_(True))
            .where(ResultRow.severity >= min_severity)
            .where(ResultRow.post_id.not_in(select(ReviewRow.post_id)))
        )
        if signal is not None:
            stmt = stmt.where(ResultRow.signal_kinds.contains(f",{signal},"))
        with self._session() as s:
            return int(s.scalar(stmt) or 0)

    # -- reviews / training store -------------------------------------------

    def save_review(self, review: ReviewDecision) -> None:
        self.record_activity(review.reviewer_id, "review", review.decided_at)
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
            s.add(ReviewerActivityRow(reviewer_id=resolver_id, kind="appeal", ts=appeal.resolved_at))
            return appeal

    def list_appeals(self, status: str | None = None) -> list[Appeal]:
        stmt = select(AppealRow).order_by(AppealRow.created_at.desc())
        if status is not None:
            stmt = stmt.where(AppealRow.status == status)
        with self._session() as s:
            return [Appeal.model_validate(r.payload) for r in s.scalars(stmt)]

    # -- audit (append-only) -------------------------------------------------

    def append_audit(self, record: AuditRecord) -> AuditRecord:
        """Insert one record, chained to the previous one by hash. Returns the stored record."""
        from hhd.audit import record_digest

        with self._session() as s, s.begin():
            if self.engine.dialect.name == "postgresql":
                # Serialise appends so concurrent API workers cannot fork the hash chain.
                s.execute(text("SELECT pg_advisory_xact_lock(717171)"))
            last = s.scalars(select(AuditRow).order_by(AuditRow.seq.desc()).limit(1)).first()
            prev = last.payload.get("record_hash") if last is not None else None
            chained = record.model_copy(update={"prev_hash": prev, "record_hash": None})
            chained = chained.model_copy(update={"record_hash": record_digest(chained)})
            s.add(
                AuditRow(
                    audit_id=chained.audit_id,
                    post_id=chained.post_id,
                    created_at=chained.created_at,
                    payload=chained.model_dump(mode="json"),
                )
            )
        return chained

    def iter_audit(
        self, since: datetime | None = None, until: datetime | None = None, batch: int = 500
    ) -> Iterator[AuditRecord]:
        """All audit records in insertion order, optionally bounded by ``created_at``."""
        last_seq = 0
        while True:
            stmt = select(AuditRow).where(AuditRow.seq > last_seq).order_by(AuditRow.seq).limit(batch)
            if since is not None:
                stmt = stmt.where(AuditRow.created_at >= since)
            if until is not None:
                stmt = stmt.where(AuditRow.created_at < until)
            with self._session() as s:
                rows = list(s.scalars(stmt))
            if not rows:
                return
            for row in rows:
                yield AuditRecord.model_validate(row.payload)
            last_seq = rows[-1].seq

    def audit_for_post(self, post_id: str) -> list[AuditRecord]:
        stmt = select(AuditRow).where(AuditRow.post_id == post_id).order_by(AuditRow.seq)
        with self._session() as s:
            return [AuditRecord.model_validate(r.payload) for r in s.scalars(stmt)]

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

    # -- posts, threads, deletions ------------------------------------------

    def get_post(self, post_id: str) -> PostRecord | None:
        with self._session() as s:
            row = s.get(PostRow, post_id)
            return PostRecord.model_validate(row.payload) if row else None

    def thread(self, root_id: str) -> list[PostRecord]:
        """Every stored post in the thread rooted at ``root_id`` (the root too, if stored),
        ordered by creation time. Built from reply references alone (FR-02)."""
        ids = select(ThreadEdgeRow.post_id).where(ThreadEdgeRow.root_id == root_id)
        stmt = (
            select(PostRow)
            .where(or_(PostRow.post_id == root_id, PostRow.post_id.in_(ids)))
            .order_by(PostRow.created_at)
        )
        with self._session() as s:
            return [PostRecord.model_validate(r.payload) for r in s.scalars(stmt)]

    @staticmethod
    def _uri_hash(uri: str) -> str:
        return hashlib.sha256(uri.encode("utf-8")).hexdigest()

    def is_tombstoned(self, uri: str) -> bool:
        with self._session() as s:
            return s.get(TombstoneRow, self._uri_hash(uri)) is not None

    def delete_post(self, post_id: str) -> dict[str, int]:
        """Honour an author deletion: drop the text everywhere it is stored and leave a
        hashed tombstone. Reviews (no text), appeals and the append-only audit log,
        which holds only the hashed content reference, are kept."""
        counts: dict[str, int] = {}
        with self._session() as s, s.begin():
            for name, model, col in (
                ("posts", PostRow, PostRow.post_id),
                ("scores", ScoreRow, ScoreRow.post_id),
                ("results", ResultRow, ResultRow.post_id),
                ("training_store", TrainingStoreRow, TrainingStoreRow.post_id),
                ("flagged_events", FlaggedEventRow, FlaggedEventRow.post_id),
                ("thread_edges", ThreadEdgeRow, ThreadEdgeRow.post_id),
                ("dedupe_index", DedupeRow, DedupeRow.post_id),
            ):
                counts[name] = int(s.execute(delete(model).where(col == post_id)).rowcount or 0)
            s.merge(TombstoneRow(uri_hash=self._uri_hash(post_id), deleted_at=utcnow()))
        return counts

    def purge_before(self, cutoff: datetime) -> dict[str, int]:
        """Retention: remove posts, scores and results decided before ``cutoff`` unless an
        appeal on them is still open. Audit, reviews and the training store are kept."""
        open_appeals = select(AppealRow.post_id).where(AppealRow.status == "open")
        old = (
            select(ResultRow.post_id)
            .where(ResultRow.created_at < cutoff)
            .where(ResultRow.post_id.not_in(open_appeals))
        )
        counts = {"results": 0, "posts": 0, "scores": 0, "thread_edges": 0}
        with self._session() as s, s.begin():
            ids = list(s.scalars(old))
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                for name, model, col in (
                    ("scores", ScoreRow, ScoreRow.post_id),
                    ("posts", PostRow, PostRow.post_id),
                    ("results", ResultRow, ResultRow.post_id),
                    ("thread_edges", ThreadEdgeRow, ThreadEdgeRow.post_id),
                ):
                    counts[name] += int(s.execute(delete(model).where(col.in_(chunk))).rowcount or 0)
            counts["dedupe_index"] = int(s.execute(delete(DedupeRow).where(DedupeRow.first_seen < cutoff)).rowcount or 0)
        return counts

    # -- de-duplication -------------------------------------------------------

    def dedupe_lookup(self, key: str, since: datetime) -> str | None:
        with self._session() as s:
            row = s.get(DedupeRow, key)
            if row is None:
                return None
            first = _utc(row.first_seen)
            return row.post_id if first is not None and first >= since else None

    def dedupe_record(self, key: str, post_id: str, ts: datetime) -> None:
        with self._session() as s, s.begin():
            s.merge(DedupeRow(dedupe_key=key, post_id=post_id, first_seen=ts))

    # -- ingest gaps -----------------------------------------------------------

    def record_gap(self, source: str, start_us: int, end_us: int) -> None:
        with self._session() as s, s.begin():
            s.add(IngestGapRow(source=source, start_us=start_us, end_us=end_us, detected_at=utcnow()))

    def gaps(self) -> list[dict[str, Any]]:
        with self._session() as s:
            return [
                {"source": r.source, "start_us": r.start_us, "end_us": r.end_us, "detected_at": _utc(r.detected_at)}
                for r in s.scalars(select(IngestGapRow).order_by(IngestGapRow.id))
            ]

    # -- label state -------------------------------------------------------------

    def active_labels(self, uri: str) -> set[str]:
        stmt = select(LabelStateRow.label).where(LabelStateRow.uri == uri).where(LabelStateRow.active.is_(True))
        with self._session() as s:
            return set(s.scalars(stmt))

    def set_label(self, uri: str, label: str, active: bool) -> None:
        with self._session() as s, s.begin():
            s.merge(LabelStateRow(uri=uri, label=label, active=active, updated_at=utcnow()))

    def label_counts(self) -> dict[str, int]:
        with self._session() as s:
            active = s.scalar(select(func.count()).select_from(LabelStateRow).where(LabelStateRow.active.is_(True)))
            negated = s.scalar(select(func.count()).select_from(LabelStateRow).where(LabelStateRow.active.is_(False)))
        return {"active": int(active or 0), "negated": int(negated or 0)}

    # -- appeals write-back ----------------------------------------------------

    def get_appeal(self, post_id: str) -> Appeal | None:
        with self._session() as s:
            row = s.get(AppealRow, post_id)
            return Appeal.model_validate(row.payload) if row else None

    def write_training_label(self, post_id: str, decision: Decision, provenance: dict[str, Any]) -> None:
        """Replace the training-store row for ``post_id`` with a corrected label (policy A3)."""
        with self._session() as s, s.begin():
            post_row = s.get(PostRow, post_id)
            text = post_row.payload.get("text", "") if post_row else ""
            s.execute(delete(TrainingStoreRow).where(TrainingStoreRow.post_id == post_id))
            s.add(
                TrainingStoreRow(
                    post_id=post_id,
                    text=text,
                    label=decision.model_dump(mode="json"),
                    provenance=provenance,
                    created_at=utcnow(),
                )
            )

    # -- reviewer wellbeing (NFR-12) ------------------------------------------

    def record_activity(self, reviewer_id: str, kind: str, ts: datetime | None = None) -> None:
        with self._session() as s, s.begin():
            s.add(ReviewerActivityRow(reviewer_id=reviewer_id, kind=kind, ts=ts or utcnow()))

    def reviewer_session(self, reviewer_id: str, now: datetime | None = None) -> dict[str, Any]:
        """The reviewer's current session, derived from activity timestamps.

        A session is a run of activity with no gap of ``BREAK_MINUTES`` or more; a gap that
        long is a break and ends the session. The caps come from the annotation guidelines
        and ethics section 10: 45 minutes, 150 items, at most two sessions a day."""
        now = _utc(now) or utcnow()
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        since = min(day_start, now - timedelta(hours=12))
        stmt = (
            select(ReviewerActivityRow)
            .where(ReviewerActivityRow.reviewer_id == reviewer_id)
            .where(ReviewerActivityRow.ts >= since)
            .order_by(ReviewerActivityRow.ts)
        )
        with self._session() as s:
            events = [(_utc(r.ts) or now, r.kind) for r in s.scalars(stmt)]
        gap = timedelta(minutes=BREAK_MINUTES)
        sessions: list[list[tuple[datetime, str]]] = []
        for ev in events:
            if sessions and ev[0] - sessions[-1][-1][0] < gap:
                sessions[-1].append(ev)
            else:
                sessions.append([ev])
        sessions_today = sum(1 for sess in sessions if sess[0][0] >= day_start)
        current = sessions[-1] if sessions and now - sessions[-1][-1][0] < gap else None
        started = current[0][0] if current else None
        last = current[-1][0] if current else (sessions[-1][-1][0] if sessions else None)
        items = sum(1 for _, kind in current if kind in ("review", "appeal")) if current else 0
        minutes = round((now - started).total_seconds() / 60.0, 1) if started else 0.0
        reasons = []
        if items >= SESSION_ITEM_CAP:
            reasons.append("item_cap")
        if minutes >= SESSION_MINUTE_CAP:
            reasons.append("minute_cap")
        if current is None and sessions_today >= DAILY_SESSION_CAP:
            reasons.append("daily_session_cap")
        break_remaining = 0.0
        if current is not None and reasons and last is not None:
            break_remaining = round(max(0.0, BREAK_MINUTES - (now - last).total_seconds() / 60.0), 1)
        return {
            "reviewer_id": reviewer_id,
            "active": current is not None,
            "session_started_at": started,
            "last_activity_at": last,
            "items_reviewed": items,
            "minutes": minutes,
            "sessions_today": sessions_today,
            "item_cap": SESSION_ITEM_CAP,
            "minute_cap": SESSION_MINUTE_CAP,
            "break_minutes": BREAK_MINUTES,
            "daily_session_cap": DAILY_SESSION_CAP,
            "cap_reached": bool(reasons),
            "reasons": reasons,
            "break_remaining_minutes": break_remaining,
        }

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
