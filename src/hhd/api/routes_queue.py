"""GET /queue, GET /results/{post_id}, GET /results/{post_id}/thread, POST /reviews,
and the reviewer wellbeing session (GET/POST /reviewers/{reviewer_id}/session)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel

from hhd.actions.review_actions import apply_human_decision
from hhd.api.deps import get_audit_factory, get_harassment_aggregator, get_labeler, get_repo, get_settings
from hhd.config import Settings
from hhd.schemas import AuditRecord, Decision, ModerationResult, PostRecord, ReviewDecision, utcnow
from hhd.storage.db import triage_fields

router = APIRouter(tags=["queue"])

SignalFilter = Literal["pile_on", "repeat_targeting"]


class QueueItem(ModerationResult):
    """A queue entry: the stored result plus triage context computed at read time."""

    has_signal_alert: bool = False
    signal_authors: int = 0
    thread_root: str | None = None
    harassment_score: float | None = None


class ThreadEntry(BaseModel):
    post: PostRecord
    system_decision: Decision | None = None
    band: str | None = None
    needs_review: bool | None = None
    is_selected: bool = False


class ThreadView(BaseModel):
    root: str
    post_id: str
    items: list[ThreadEntry]


class ReviewerSession(BaseModel):
    reviewer_id: str
    active: bool
    session_started_at: Any = None
    last_activity_at: Any = None
    items_reviewed: int
    minutes: float
    sessions_today: int
    item_cap: int
    minute_cap: int
    break_minutes: int
    daily_session_cap: int
    cap_reached: bool
    reasons: list[str]
    break_remaining_minutes: float


def _target_id(post: PostRecord) -> str | None:
    target = post.parent_author_id or post.reply_root
    return None if not target or target == post.author_id else target


def _queue_item(result: ModerationResult, aggregator: Any | None) -> QueueItem:
    meta = triage_fields(result.model_dump(mode="json"))
    score: float | None = None
    if aggregator is not None:
        target = _target_id(result.post)
        if target is not None:
            try:
                score = aggregator.model_score(target, utcnow())
            except Exception:  # advisory only; never break the queue
                score = None
    return QueueItem(
        **result.model_dump(),
        has_signal_alert=meta["has_signal_alert"],
        signal_authors=meta["signal_authors"],
        thread_root=meta["thread_root"],
        harassment_score=score,
    )


@router.get("/queue", response_model=list[QueueItem])
def queue(
    response: Response,
    repo: Annotated[Any, Depends(get_repo)],
    aggregator: Annotated[Any, Depends(get_harassment_aggregator)],
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    min_severity: Annotated[int, Query(ge=0, le=3)] = 0,
    order: Annotated[Literal["triage", "recent", "interleaved"], Query()] = "triage",
    signal: Annotated[SignalFilter | None, Query()] = None,
) -> list[QueueItem]:
    """Unreviewed items. ``order=triage`` (default): severity, alert-level harassment signal,
    distinct signal authors, risk, then oldest first. ``order=recent``: severity, newest first.
    ``order=interleaved``: triage order merged 2 high-severity-or-alert items to 1 lower item
    (ethics section 10); the dashboard's default.
    The total matching count is returned in ``X-Total-Count``."""
    items = repo.queue(limit=limit, offset=offset, min_severity=min_severity, order=order, signal=signal)
    count = getattr(repo, "queue_count", None)
    if callable(count):
        response.headers["X-Total-Count"] = str(count(min_severity=min_severity, signal=signal))
    return [_queue_item(r, aggregator) for r in items]


# Declared before the catch-all result route so ``/thread`` is not swallowed by ``{post_id:path}``.
@router.get("/results/{post_id:path}/thread", response_model=ThreadView)
def get_thread(post_id: str, repo: Annotated[Any, Depends(get_repo)]) -> ThreadView:
    """The stored thread around a result, rebuilt from reply references (FR-24)."""
    result = repo.get_result(post_id)
    if result is None:
        raise HTTPException(status_code=404, detail="result not found")
    root = result.post.reply_root or result.post.post_id
    thread_fn = getattr(repo, "thread", None)
    posts: list[PostRecord] = list(thread_fn(root)) if callable(thread_fn) else []
    if not any(p.post_id == post_id for p in posts):
        posts.append(result.post)
    entries: list[ThreadEntry] = []
    for p in posts:
        r = result if p.post_id == post_id else repo.get_result(p.post_id)
        entries.append(
            ThreadEntry(
                post=p,
                system_decision=r.system_decision if r else None,
                band=r.router.band if r else None,
                needs_review=r.needs_review if r else None,
                is_selected=p.post_id == post_id,
            )
        )
    return ThreadView(root=root, post_id=post_id, items=entries)


@router.get("/results/{post_id:path}", response_model=ModerationResult)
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
    labeler: Annotated[Any, Depends(get_labeler)],
) -> ReviewDecision:
    """Record a reviewer decision: write it back to the training store (FR-31), append a
    human audit record (FR-32) and reconcile platform labels, negating overturned ones (FR-26)."""
    result = repo.get_result(review.post_id)
    if result is None:
        raise HTTPException(status_code=404, detail="result not found")
    repo.save_review(review)
    repo.append_audit(make_audit(review, settings, automated=False, reviewer_id=review.reviewer_id, result=result))
    apply_human_decision(result, review.decision, labeler)
    return review


def _session(repo: Any, reviewer_id: str) -> ReviewerSession:
    fn = getattr(repo, "reviewer_session", None)
    if not callable(fn):
        raise HTTPException(status_code=501, detail="reviewer sessions need the SQL repository")
    return ReviewerSession(**fn(reviewer_id))


@router.get("/reviewers/{reviewer_id}/session", response_model=ReviewerSession)
def get_session(reviewer_id: str, repo: Annotated[Any, Depends(get_repo)]) -> ReviewerSession:
    """Items reviewed and minutes in the reviewer's current session, with the wellbeing caps
    (45 minutes, 150 items, 15-minute break, two sessions a day; NFR-12)."""
    return _session(repo, reviewer_id)


@router.post("/reviewers/{reviewer_id}/session", response_model=ReviewerSession)
def start_session(reviewer_id: str, repo: Annotated[Any, Depends(get_repo)]) -> ReviewerSession:
    """Mark that the reviewer opened the queue, so the session clock starts before the first
    decision. Calling it inside an active session only extends that session."""
    current = _session(repo, reviewer_id)
    if current.cap_reached:
        # A break is due: recording activity now would restart the break clock.
        return current
    record = getattr(repo, "record_activity", None)
    if callable(record):
        record(reviewer_id, "start")
    return _session(repo, reviewer_id)
