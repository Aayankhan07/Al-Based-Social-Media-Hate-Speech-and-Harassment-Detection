"""GET /health (no auth)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from hhd import __version__
from hhd.api.deps import get_settings
from hhd.config import Settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    model_version: str
    policy_version: str


@router.get("/health", response_model=HealthResponse)
def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    return HealthResponse(
        version=__version__,
        model_version=settings.model_version,
        policy_version=settings.policy_version,
    )
