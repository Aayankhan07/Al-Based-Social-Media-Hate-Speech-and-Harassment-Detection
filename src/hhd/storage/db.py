"""SQLAlchemy 2.0 table definitions and engine factory. Pydantic models are stored as JSON payloads."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    pass


class PostRow(Base):
    __tablename__ = "posts"
    post_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    platform: Mapped[str] = mapped_column(String(16), index=True)
    author_id: Mapped[str] = mapped_column(String(128), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict] = mapped_column(JSON)


class ScoreRow(Base):
    __tablename__ = "scores"
    post_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    risk: Mapped[float] = mapped_column(Float)
    payload: Mapped[dict] = mapped_column(JSON)


class ResultRow(Base):
    __tablename__ = "results"
    post_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    band: Mapped[str] = mapped_column(String(16), index=True)
    action: Mapped[str] = mapped_column(String(16), index=True)
    category: Mapped[str] = mapped_column(String(16))
    severity: Mapped[int] = mapped_column(Integer, index=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    payload: Mapped[dict] = mapped_column(JSON)
    # Triage columns (Phase 4). Derived from the payload in ``triage_fields`` when the row
    # is saved; ``ensure_result_columns`` adds and backfills them on an older database.
    has_signal_alert: Mapped[bool] = mapped_column(Boolean, index=True, default=False)
    signal_authors: Mapped[int] = mapped_column(Integer, default=0)
    signal_kinds: Mapped[str] = mapped_column(String(64), default="")
    risk: Mapped[float] = mapped_column(Float, default=0.0)
    thread_root: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)


def triage_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Triage columns for one stored ModerationResult payload.

    ``has_signal_alert``: any aggregator signal at level ``alert``. ``signal_authors``:
    distinct authors across all signals. ``signal_kinds``: ``,pile_on,repeat_targeting,``
    style list for filtering. ``risk``: the fast-tier routing score. ``thread_root``: the
    reply root, or the post itself for a top-level post."""
    signals = payload.get("signals") or []
    authors: set[str] = set()
    kinds: set[str] = set()
    for sig in signals:
        authors.update(sig.get("author_ids") or [])
        if sig.get("signal"):
            kinds.add(str(sig["signal"]))
    post = payload.get("post") or {}
    router = payload.get("router") or {}
    return {
        "has_signal_alert": any(sig.get("level") == "alert" for sig in signals),
        "signal_authors": len(authors),
        "signal_kinds": ("," + ",".join(sorted(kinds)) + ",") if kinds else "",
        "risk": float(router.get("score") or 0.0),
        "thread_root": post.get("reply_root") or post.get("post_id"),
    }


class ReviewerActivityRow(Base):
    """One row per reviewer action (session start, review, appeal resolution). Sessions for
    the wellbeing caps (NFR-12) are derived from these timestamps."""

    __tablename__ = "reviewer_activity"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    reviewer_id: Mapped[str] = mapped_column(String(128), index=True)
    kind: Mapped[str] = mapped_column(String(16))
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class ReviewRow(Base):
    __tablename__ = "reviews"
    post_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    reviewer_id: Mapped[str] = mapped_column(String(128), index=True)
    action: Mapped[str] = mapped_column(String(16))
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict] = mapped_column(JSON)


class AppealRow(Base):
    __tablename__ = "appeals"
    post_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict] = mapped_column(JSON)


class AuditRow(Base):
    """Append-only. `Repo` exposes no update/delete for it."""

    __tablename__ = "audit"
    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    audit_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    post_id: Mapped[str] = mapped_column(String(128), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    payload: Mapped[dict] = mapped_column(JSON)


class FlaggedEventRow(Base):
    __tablename__ = "flagged_events"
    post_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    author_id: Mapped[str] = mapped_column(String(128), index=True)
    target_id: Mapped[str] = mapped_column(String(128), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class TrainingStoreRow(Base):
    __tablename__ = "training_store"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    post_id: Mapped[str] = mapped_column(String(128), index=True)
    text: Mapped[str] = mapped_column(Text)
    label: Mapped[dict] = mapped_column(JSON)
    provenance: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ThreadEdgeRow(Base):
    """Reply references for thread reconstruction (FR-02) without extra API calls."""

    __tablename__ = "thread_edges"
    post_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    root_id: Mapped[str] = mapped_column(String(128), index=True)
    parent_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DedupeRow(Base):
    """First post seen for a normalised-text key; later copies reuse its decision (FR-07)."""

    __tablename__ = "dedupe_index"
    dedupe_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    post_id: Mapped[str] = mapped_column(String(128))
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class TombstoneRow(Base):
    """Posts deleted by their author. Keyed on the sha256 of the URI so the
    tombstone itself holds no identifier; a replayed create is dropped."""

    __tablename__ = "tombstones"
    uri_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    deleted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class IngestGapRow(Base):
    __tablename__ = "ingest_gaps"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(32))
    start_us: Mapped[int] = mapped_column(BigInteger)
    end_us: Mapped[int] = mapped_column(BigInteger)
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class LabelStateRow(Base):
    """Labels currently emitted per subject, so overturns negate exactly what was applied (FR-26)."""

    __tablename__ = "label_state"
    uri: Mapped[str] = mapped_column(String(256), primary_key=True)
    label: Mapped[str] = mapped_column(String(64), primary_key=True)
    active: Mapped[bool] = mapped_column(Boolean)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
    # WAL lets the API read while ingest writes; NORMAL sync is durable across app
    # crashes and avoids an fsync per transaction.
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA synchronous=NORMAL")
    cur.execute("PRAGMA busy_timeout=5000")
    cur.close()


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        if ":memory:" in url or url.rstrip("/") + "//" in {"sqlite://", "sqlite+pysqlite://"}:
            return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
        engine = create_engine(url, connect_args={"check_same_thread": False})
        event.listen(engine, "connect", _sqlite_pragmas)
        return engine
    return create_engine(url, pool_pre_ping=True)


_SQLITE_AUDIT_GUARDS = (
    "CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit "
    "BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END",
    "CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit "
    "BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END",
)
_PG_AUDIT_GUARDS = (
    "CREATE OR REPLACE FUNCTION hhd_audit_append_only() RETURNS trigger AS $$ "
    "BEGIN RAISE EXCEPTION 'audit is append-only'; END; $$ LANGUAGE plpgsql",
    "DROP TRIGGER IF EXISTS audit_append_only ON audit",
    "CREATE TRIGGER audit_append_only BEFORE UPDATE OR DELETE ON audit "
    "FOR EACH ROW EXECUTE FUNCTION hhd_audit_append_only()",
)


def ensure_audit_guards(engine: Engine) -> None:
    """Make the audit table append-only at the database level (FR-32, NFR-08):
    UPDATE and DELETE raise, whatever code issues them. Idempotent."""
    statements = {"sqlite": _SQLITE_AUDIT_GUARDS, "postgresql": _PG_AUDIT_GUARDS}.get(engine.dialect.name, ())
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))


_RESULT_COLUMNS: dict[str, str] = {
    "has_signal_alert": "BOOLEAN NOT NULL DEFAULT FALSE",
    "signal_authors": "INTEGER NOT NULL DEFAULT 0",
    "signal_kinds": "VARCHAR(64) NOT NULL DEFAULT ''",
    "risk": "FLOAT NOT NULL DEFAULT 0",
    "thread_root": "VARCHAR(128)",
}


def ensure_result_columns(engine: Engine) -> list[str]:
    """Idempotent startup migration for databases created before the triage columns.

    ``create_all`` never alters an existing table, so on an older SQLite or PostgreSQL
    database this adds each missing ``results`` column with ``ALTER TABLE ... ADD COLUMN``,
    creates its index, and backfills the values from the stored payloads. Returns the
    columns it added (empty on a current database)."""
    existing = {c["name"] for c in inspect(engine).get_columns("results")}
    missing = [name for name in _RESULT_COLUMNS if name not in existing]
    if not missing:
        return []
    with engine.begin() as conn:
        for name in missing:
            conn.execute(text(f"ALTER TABLE results ADD COLUMN {name} {_RESULT_COLUMNS[name]}"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_results_has_signal_alert ON results (has_signal_alert)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_results_thread_root ON results (thread_root)"))
        rows = conn.execute(text("SELECT post_id, payload FROM results")).all()
        for post_id, payload in rows:
            data = json.loads(payload) if isinstance(payload, str) else payload
            conn.execute(
                text(
                    "UPDATE results SET has_signal_alert = :has_signal_alert, signal_authors = :signal_authors, "
                    "signal_kinds = :signal_kinds, risk = :risk, thread_root = :thread_root WHERE post_id = :pid"
                ),
                {**triage_fields(data or {}), "pid": post_id},
            )
    return missing


def init_db(url: str) -> Engine:
    """Create an engine for `url` and ensure all tables, the triage columns and the audit
    guards exist.

    Schema management is ``create_all`` (new tables only) plus the idempotent column
    migration in ``ensure_result_columns``; see docs/17-deployment-runbook.md."""
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    ensure_result_columns(engine)
    ensure_audit_guards(engine)
    return engine


__all__ = [
    "Base",
    "PostRow",
    "ScoreRow",
    "ResultRow",
    "ReviewRow",
    "AppealRow",
    "AuditRow",
    "FlaggedEventRow",
    "TrainingStoreRow",
    "ThreadEdgeRow",
    "DedupeRow",
    "TombstoneRow",
    "IngestGapRow",
    "LabelStateRow",
    "ensure_audit_guards",
    "ensure_result_columns",
    "triage_fields",
    "ReviewerActivityRow",
    "make_engine",
    "init_db",
]
