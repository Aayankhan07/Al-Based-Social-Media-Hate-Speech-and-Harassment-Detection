"""Wiring for ``hhd ingest replay`` and ``hhd ingest jetstream``.

Both commands build the same handlers around ``IngestService`` and hand them to
``jetstream.consume`` (via ``replay_file`` or ``run_jetstream``). The only
differences are where frames come from and the ethics gate, which applies to
the live socket alone.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

from hhd.config import Settings
from hhd.ingest.pseudonym import default_salt
from hhd.ingest.service import IngestService
from hhd.schemas import PostRecord

log = logging.getLogger(__name__)


def build_offline_pipeline(settings: Settings, *, labeler: bool = True) -> tuple[Any, Any, Any]:
    """Pipeline with the marker-driven ``FakeScorer``, the configured router and reasoner
    (``stub`` by default), the SQL repo and an in-process labeler. No model download,
    no network. Returns (pipeline, repo, labeler or None)."""
    from datetime import timedelta

    from hhd.actions.labeler_client import offline_labeler
    from hhd.aggregate.aggregator import HarassmentAggregator
    from hhd.pipeline import Pipeline
    from hhd.reasoner.reasoner import PolicyReasoner
    from hhd.router import Router
    from hhd.schemas import utcnow
    from hhd.storage.db import init_db
    from hhd.storage.repo import Repo
    from hhd.testing import FakeScorer

    repo = Repo(init_db(settings.database_url))
    sink = offline_labeler(state=repo) if labeler else None
    aggregator = HarassmentAggregator(settings)
    lookback = max(timedelta(days=settings.repeat_window_days), timedelta(hours=settings.pile_on_window_hours))
    aggregator.load_from_rows(repo.flagged_events(since=utcnow() - lookback))
    pipeline = Pipeline(
        settings=settings,
        scorer=FakeScorer(),
        router=Router(settings, None),
        reasoner=PolicyReasoner(settings),
        aggregator=aggregator,
        repo=repo,
        actions=[sink] if sink is not None else [],
    )
    return pipeline, repo, sink


Handlers = tuple[
    Callable[[PostRecord], Awaitable[Any]],
    Callable[[str], Awaitable[Any]],
    Callable[[int, int], Awaitable[Any]],
]


def local_handlers(service: IngestService) -> Handlers:
    return service.ahandle, service.adelete, service.agap


def api_handlers(settings: Settings, client: httpx.AsyncClient | None = None) -> Handlers:
    """Handlers that send everything to a running API (``/v1/ingest``)."""
    from hhd.ingest.discord_bot import api_handler

    http = client or httpx.AsyncClient(timeout=30.0)
    base = settings.api_url.rstrip("/")
    headers = {"Authorization": f"Bearer {settings.api_token}"}

    async def on_delete(uri: str) -> None:
        resp = await http.post(f"{base}/v1/ingest/delete", json={"uri": uri}, headers=headers)
        resp.raise_for_status()

    async def on_gap(start_us: int, end_us: int) -> None:
        log.error("jetstream gap %d -> %d (recorded in this process's log only in --via-api mode)", start_us, end_us)

    return api_handler(settings, http), on_delete, on_gap


async def replay(
    settings: Settings,
    path: str | Path,
    *,
    via_api: bool = False,
    service: IngestService | None = None,
    cursor_path: str | Path | None = None,
    real_model: bool = False,
) -> dict[str, Any]:
    """Replay a recorded JSONL file through the live code path. Returns a summary.
    In-process replay uses the ``FakeScorer`` unless ``real_model`` is set."""
    from hhd.ingest.jetstream import replay_file

    if via_api:
        handler, on_delete, _ = api_handlers(settings)
    else:
        if service is None:
            if real_model:
                from hhd.actions.labeler_client import offline_labeler
                from hhd.pipeline import build_default_pipeline

                pipeline = build_default_pipeline(settings)
                if not settings.labeler_token:
                    pipeline.actions.append(offline_labeler(state=pipeline.repo))
                repo = pipeline.repo
            else:
                pipeline, repo, _ = build_offline_pipeline(settings)
            service = IngestService(pipeline, repo, settings.dedupe_window_hours)
        handler, on_delete, _ = local_handlers(service)
    stats = await replay_file(path, handler, default_salt(settings), on_delete=on_delete, cursor_path=cursor_path)
    summary: dict[str, Any] = {"frames": asdict(stats)}
    if service is not None:
        summary["ingest"] = asdict(service.counters)
    return summary


async def live(settings: Settings, *, via_api: bool = False, cursor_path: str | Path | None = None) -> None:
    """Tail the live Jetstream socket. ``run_jetstream`` refuses without the ethics gate."""
    from hhd.ingest.jetstream import require_live_ingest_approved, run_jetstream

    require_live_ingest_approved(settings)
    if via_api:
        handler, on_delete, on_gap = api_handlers(settings)
    else:
        from hhd.pipeline import build_default_pipeline

        pipeline = build_default_pipeline(settings)
        service = IngestService(pipeline, pipeline.repo, settings.dedupe_window_hours)
        handler, on_delete, on_gap = local_handlers(service)
    await run_jetstream(settings, handler, cursor_path, on_delete=on_delete, on_gap=on_gap)


__all__ = ["build_offline_pipeline", "local_handlers", "api_handlers", "replay", "live"]
