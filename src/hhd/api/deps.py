"""FastAPI dependencies. Everything heavy is built lazily and cached per process
so tests can override any of them through ``app.dependency_overrides``."""

from __future__ import annotations

import hmac
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from hhd.config import Settings
from hhd.config import get_settings as _load_settings
from hhd.schemas import AuditRecord, Scorer

Strength = Literal["low", "high"]


@dataclass
class RuntimeSettings:
    """In-process state behind the /settings endpoints."""

    strength: Strength = "low"
    allowlist: list[str] = field(default_factory=list)


@dataclass
class _State:
    settings: Settings | None = None
    scorer: Scorer | None = None
    repo: Any | None = None
    pipeline: Any | None = None
    ingest: Any | None = None
    labeler: Any | None = None


runtime_settings = RuntimeSettings()
_state = _State()
_bearer = HTTPBearer(auto_error=False)


def reset_state() -> None:
    """Drop cached singletons (used by tests and the CLI)."""
    global runtime_settings
    _state.settings = None
    _state.scorer = None
    _state.repo = None
    _state.pipeline = None
    _state.ingest = None
    _state.labeler = None
    runtime_settings = RuntimeSettings()


def get_settings() -> Settings:
    if _state.settings is None:
        _state.settings = _load_settings()
    return _state.settings


def get_runtime_settings() -> RuntimeSettings:
    return runtime_settings


def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not hmac.compare_digest(credentials.credentials.encode(), settings.api_token.encode())
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


def get_pipeline(settings: Annotated[Settings, Depends(get_settings)]) -> Any:
    if _state.pipeline is None:
        from hhd.pipeline import build_default_pipeline

        pipeline = build_default_pipeline(settings)
        pipeline.set_allowlist(runtime_settings.allowlist)
        if runtime_settings.strength != "low":
            pipeline.set_strength(runtime_settings.strength)
        _state.pipeline = pipeline
    return _state.pipeline


def get_scorer(settings: Annotated[Settings, Depends(get_settings)]) -> Scorer:
    if _state.scorer is None:
        if _state.pipeline is not None:
            _state.scorer = _state.pipeline.scorer
        else:
            from hhd.models.fast_tier import get_scorer as _build

            _state.scorer = _build(settings)
    return _state.scorer


def get_repo(settings: Annotated[Settings, Depends(get_settings)]) -> Any:
    if _state.repo is None:
        if _state.pipeline is not None:
            _state.repo = _state.pipeline.repo
        else:
            from hhd.storage.db import init_db
            from hhd.storage.repo import Repo

            _state.repo = Repo(init_db(settings.database_url))
    return _state.repo


def get_ingest_service(
    settings: Annotated[Settings, Depends(get_settings)],
    pipeline: Annotated[Any, Depends(get_pipeline)],
    repo: Annotated[Any, Depends(get_repo)],
) -> Any:
    """Shared ``IngestService`` (URI idempotency, deletions, thread context, score-once)."""
    if _state.ingest is None or _state.ingest.pipeline is not pipeline:
        from hhd.ingest.service import IngestService

        _state.ingest = IngestService(pipeline, repo, settings.dedupe_window_hours)
    return _state.ingest


def get_labeler(
    settings: Annotated[Settings, Depends(get_settings)],
    repo: Annotated[Any, Depends(get_repo)],
) -> Any | None:
    """LabelerClient for reviewer and appeal follow-ups, or None when no labeler is configured."""
    if not settings.labeler_token:
        return None
    if _state.labeler is None:
        from hhd.actions.labeler_client import LabelerClient

        state = repo if hasattr(repo, "active_labels") else None
        _state.labeler = LabelerClient(settings.labeler_url, settings.labeler_token, state=state)
    return _state.labeler


def get_harassment_aggregator(settings: Annotated[Settings, Depends(get_settings)]) -> Any | None:
    """The pipeline's HarassmentAggregator when the harassment model is enabled, else None.
    Queue items use it for the advisory ``harassment_score``."""
    if not getattr(settings, "harassment_model_enabled", False):
        return None
    return getattr(get_pipeline(settings), "aggregator", None)


def get_audit_factory() -> Callable[..., AuditRecord]:
    from hhd.audit import make_audit

    return make_audit


def get_policy_loader() -> Callable[[str], tuple[str, str]]:
    """Returns ``load_policy(path) -> (text, version)``; falls back to a plain
    file read if the reasoner package is unavailable."""
    try:
        from hhd.reasoner.reasoner import load_policy

        return load_policy
    except ImportError:  # pragma: no cover - only when Task 4 is missing

        def _fallback(path: str) -> tuple[str, str]:
            from pathlib import Path

            return Path(path).read_text(encoding="utf-8"), get_settings().policy_version

        return _fallback


__all__ = [
    "RuntimeSettings",
    "runtime_settings",
    "reset_state",
    "get_settings",
    "get_runtime_settings",
    "require_token",
    "get_pipeline",
    "get_scorer",
    "get_repo",
    "get_audit_factory",
    "get_policy_loader",
    "get_ingest_service",
    "get_labeler",
    "get_harassment_aggregator",
]
