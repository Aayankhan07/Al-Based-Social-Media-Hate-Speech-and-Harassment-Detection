"""GET /policy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from hhd.api.deps import get_policy_loader, get_settings
from hhd.config import Settings

router = APIRouter(tags=["policy"])


class PolicyResponse(BaseModel):
    text: str
    version: str


@router.get("/policy", response_model=PolicyResponse)
def get_policy(
    settings: Annotated[Settings, Depends(get_settings)],
    load_policy: Annotated[Callable[[str], tuple[str, str]], Depends(get_policy_loader)],
) -> PolicyResponse:
    text, version = load_policy(settings.policy_path)
    return PolicyResponse(text=text, version=version)
