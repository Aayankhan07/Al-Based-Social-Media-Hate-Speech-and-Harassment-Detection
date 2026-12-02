"""GET/PUT /settings/strength and GET/PUT /settings/allowlist."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from hhd.api.deps import RuntimeSettings, get_pipeline, get_runtime_settings
from hhd.pipeline import HIGH_STRENGTH_THRESHOLDS

router = APIRouter(prefix="/settings", tags=["settings"])


class StrengthBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strength: Literal["low", "high"]


class StrengthResponse(StrengthBody):
    thresholds: dict[str, float]


class AllowlistBody(BaseModel):
    # Unknown keys are rejected so a wrong field name (e.g. ``words``) can never
    # silently save an empty allow-list.
    model_config = ConfigDict(extra="forbid")

    allowlist: list[str] = Field(default_factory=list, max_length=1000)


def _thresholds(pipeline: Any) -> dict[str, float]:
    """The default row the router is actually using (thresholds.yaml + strength)."""
    effective = getattr(pipeline, "effective_thresholds", None)
    if callable(effective):
        row = effective("default")
        if {"low", "high"} <= row.keys():
            return {"low": row["low"], "high": row["high"], "strict": row.get("strict", pipeline.threshold_strict)}
    if pipeline.strength == "high":
        return {**HIGH_STRENGTH_THRESHOLDS, "strict": pipeline.threshold_strict}
    s = pipeline.settings
    return {"low": s.threshold_low, "high": s.threshold_high, "strict": pipeline.threshold_strict}


@router.get("/strength", response_model=StrengthResponse)
def get_strength(
    rt: Annotated[RuntimeSettings, Depends(get_runtime_settings)],
    pipeline: Annotated[Any, Depends(get_pipeline)],
) -> StrengthResponse:
    return StrengthResponse(strength=rt.strength, thresholds=_thresholds(pipeline))


@router.put("/strength", response_model=StrengthResponse)
def put_strength(
    body: StrengthBody,
    rt: Annotated[RuntimeSettings, Depends(get_runtime_settings)],
    pipeline: Annotated[Any, Depends(get_pipeline)],
) -> StrengthResponse:
    pipeline.set_strength(body.strength)
    rt.strength = body.strength
    return StrengthResponse(strength=rt.strength, thresholds=_thresholds(pipeline))


@router.get("/allowlist", response_model=AllowlistBody)
def get_allowlist(rt: Annotated[RuntimeSettings, Depends(get_runtime_settings)]) -> AllowlistBody:
    return AllowlistBody(allowlist=list(rt.allowlist))


@router.put("/allowlist", response_model=AllowlistBody)
def put_allowlist(
    body: AllowlistBody,
    rt: Annotated[RuntimeSettings, Depends(get_runtime_settings)],
    pipeline: Annotated[Any, Depends(get_pipeline)],
) -> AllowlistBody:
    cleaned = sorted({k.strip() for k in body.allowlist if k.strip()})
    rt.allowlist = cleaned
    pipeline.set_allowlist(cleaned)
    return AllowlistBody(allowlist=cleaned)
