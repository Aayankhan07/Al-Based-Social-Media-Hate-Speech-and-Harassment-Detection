"""FastAPI application factory."""

from __future__ import annotations

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from hhd import __version__
from hhd.api import (
    routes_appeals,
    routes_audit,
    routes_health,
    routes_ingest,
    routes_policy,
    routes_queue,
    routes_score,
    routes_settings,
)
from hhd.api.deps import require_token

TAGS_METADATA = [
    {"name": "health", "description": "Liveness and versions."},
    {"name": "scoring", "description": "Fast tier and full cascade."},
    {"name": "queue", "description": "Review queue, results and reviewer decisions."},
    {"name": "appeals", "description": "Appeals and their resolution."},
    {"name": "audit", "description": "Article 17 style audit records and statistics."},
    {"name": "policy", "description": "Current policy text and version."},
    {"name": "settings", "description": "Strength knob and keyword allow-list."},
    {"name": "ingest", "description": "Ingest path shared by Jetstream, replay and Discord; deletions; threads."},
]

API_PREFIX = "/v1"

CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def create_app() -> FastAPI:
    app = FastAPI(
        title="hhd moderation API",
        version=__version__,
        openapi_tags=TAGS_METADATA,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(routes_health.router)
    app.include_router(routes_health.router, prefix=API_PREFIX, include_in_schema=False)
    protected = [Depends(require_token)]
    for module in (
        routes_score,
        routes_queue,
        routes_appeals,
        routes_audit,
        routes_policy,
        routes_settings,
        routes_ingest,
    ):
        # /v1 is the documented API; the unversioned paths stay as aliases for older clients.
        app.include_router(module.router, prefix=API_PREFIX, dependencies=protected)
        app.include_router(module.router, dependencies=protected, include_in_schema=False)
    return app


app = create_app()

__all__ = ["app", "create_app", "CORS_ORIGINS", "API_PREFIX"]
