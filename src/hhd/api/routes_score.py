"""POST /score and POST /moderate."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from hhd.api.deps import get_pipeline, get_scorer
from hhd.schemas import ModerationResult, PostRecord, Scorer, ScoreRecord

router = APIRouter(tags=["scoring"])


class ScoreRequest(BaseModel):
    # Kept small: scoring is synchronous CPU work and a huge batch would stall the worker.
    texts: list[str] = Field(min_length=1, max_length=256)


class ModerateRequest(BaseModel):
    post: PostRecord
    parent_text: str | None = None


@router.post("/score", response_model=list[ScoreRecord])
def score(body: ScoreRequest, scorer: Annotated[Scorer, Depends(get_scorer)]) -> list[ScoreRecord]:
    return scorer.score_texts(body.texts)


@router.post("/moderate", response_model=ModerationResult)
def moderate(body: ModerateRequest, pipeline: Annotated[Any, Depends(get_pipeline)]) -> ModerationResult:
    return pipeline.process(body.post, parent_text=body.parent_text)
