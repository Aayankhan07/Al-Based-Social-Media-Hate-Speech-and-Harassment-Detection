"""Shared data contracts for every pipeline stage.

These models are the single source of truth for field names. Stage code, the
API, the evaluation harness and the dashboard all import from here. Field
names follow docs/04-architecture.md and the fixed vocabulary in docs/13-glossary.md.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Protocol

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Label vocabulary (fixed; do not rename)
# ---------------------------------------------------------------------------

HATE3_LABELS: tuple[str, ...] = ("hate", "offensive", "normal")
HARASS_TYPES: tuple[str, ...] = ("insult", "threat", "identity_attack", "sexual_harassment")
TARGET_GROUPS: tuple[str, ...] = (
    "race_ethnicity",
    "religion",
    "gender",
    "sexual_orientation",
    "disability",
    "nationality_origin",
    "caste",
    "age",
    "other",
    "none",
)
SEVERITY_LEVELS: tuple[int, ...] = (0, 1, 2, 3)

Platform = Literal["bluesky", "discord", "dataset"]
Band = Literal["pass", "escalate", "auto_label"]
Category = Literal["hate", "harassment", "offensive", "none"]
ActionName = Literal["none", "warn", "hide", "timeout", "delete"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Stage 1: Ingestion
# ---------------------------------------------------------------------------


class PostRecord(BaseModel):
    """A single post or message after ingestion. `text` is the raw text;
    the Normalisation stage fills `text_norm` and `lang`."""

    post_id: str
    platform: Platform
    author_id: str = Field(description="Pseudonymised author identifier (hashed DID / user id).")
    text: str
    created_at: datetime = Field(default_factory=utcnow)
    reply_parent: str | None = None
    reply_root: str | None = None
    parent_author_id: str | None = None
    text_norm: str | None = None
    lang: str | None = None
    uri: str | None = Field(default=None, description="Platform URI needed to act (at:// or channel/message id).")
    cid: str | None = None


# ---------------------------------------------------------------------------
# Stage 3: Fast tier
# ---------------------------------------------------------------------------


class RationaleSpan(BaseModel):
    start: int
    end: int
    score: float = 1.0


class ScoreRecord(BaseModel):
    """Output of the fast tier for one post. Probabilities are in [0, 1]."""

    post_id: str
    model_version: str
    hate3: dict[str, float] = Field(description="Probabilities over HATE3_LABELS.")
    toxic: float
    harass_type: dict[str, float] = Field(default_factory=dict, description="Per-type probabilities over HARASS_TYPES.")
    target: dict[str, float] = Field(default_factory=dict, description="Per-group probabilities over TARGET_GROUPS.")
    severity: dict[str, float] = Field(default_factory=dict, description="Probabilities over '0'..'3'.")
    rationale: list[RationaleSpan] = Field(default_factory=list)
    latency_ms: float | None = None

    @property
    def risk(self) -> float:
        """Scalar used by the Confidence router: max of hate and the top harassment type, blended with toxic."""
        hate = self.hate3.get("hate", 0.0)
        harass = max(self.harass_type.values(), default=0.0)
        return max(hate, harass, 0.5 * self.toxic + 0.5 * max(hate, harass))

    @property
    def top_target(self) -> str:
        if not self.target:
            return "none"
        return max(self.target.items(), key=lambda kv: kv[1])[0]


class Scorer(Protocol):
    """Anything that can score texts: the fast tier, a baseline, or an API reference."""

    model_version: str

    def score_texts(self, texts: list[str]) -> list[ScoreRecord]: ...


# ---------------------------------------------------------------------------
# Stage 4: Confidence router
# ---------------------------------------------------------------------------


class RouterDecision(BaseModel):
    post_id: str
    band: Band
    score: float
    threshold_low: float
    threshold_high: float
    target_group: str = "none"
    reason: str = ""


# ---------------------------------------------------------------------------
# Stage 5: Policy reasoner
# ---------------------------------------------------------------------------


class ReasonerOutput(BaseModel):
    """Strict JSON contract returned by the Policy reasoner."""

    violation: bool
    category: Category
    target: list[str] = Field(default_factory=list)
    severity: int = Field(ge=0, le=3)
    policy_clause: str = Field(description="Clause id from policy/policy.md, e.g. 'H2' or 'E1'.")
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)
    provider: str | None = None
    model: str | None = None
    policy_version: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None


# ---------------------------------------------------------------------------
# Stage 6: Harassment aggregator
# ---------------------------------------------------------------------------


class SignalName(str, Enum):
    pile_on = "pile_on"
    repeat_targeting = "repeat_targeting"


class AggregatorSignal(BaseModel):
    signal: SignalName
    target_id: str
    author_ids: list[str]
    post_ids: list[str]
    count: int
    window_start: datetime
    window_end: datetime
    level: Literal["watch", "alert"] = "alert"


# ---------------------------------------------------------------------------
# Stage 7: Action and review
# ---------------------------------------------------------------------------


class Decision(BaseModel):
    action: ActionName = "none"
    category: Category = "none"
    target: list[str] = Field(default_factory=list)
    severity: int = Field(default=0, ge=0, le=3)
    policy_clause: str = "none"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ModerationResult(BaseModel):
    """Everything the pipeline produced for one post. Stored and shown in the queue."""

    post: PostRecord
    score: ScoreRecord
    router: RouterDecision
    reasoner: ReasonerOutput | None = None
    signals: list[AggregatorSignal] = Field(default_factory=list)
    system_decision: Decision
    needs_review: bool
    created_at: datetime = Field(default_factory=utcnow)


class ReviewDecision(BaseModel):
    post_id: str
    reviewer_id: str
    decision: Decision
    note: str = ""
    decided_at: datetime = Field(default_factory=utcnow)


class Appeal(BaseModel):
    post_id: str
    appellant_id: str
    text: str
    status: Literal["open", "upheld", "overturned"] = "open"
    created_at: datetime = Field(default_factory=utcnow)
    resolved_at: datetime | None = None
    resolver_id: str | None = None


# ---------------------------------------------------------------------------
# Stage 8: Audit log (EU DSA Article 17 shaped)
# ---------------------------------------------------------------------------


class AuditRecord(BaseModel):
    audit_id: str
    post_id: str
    platform: Platform
    content_ref: str = Field(description="Pseudonymised content reference (hash of uri).")
    decision: Decision
    ground: dict = Field(description="{'basis': 'terms', 'policy_clause': ..., 'policy_version': ...}")
    automated: bool
    automated_detection: bool = True
    redress: str = Field(default="appeal via /appeals endpoint within 30 days")
    model_version: str
    policy_version: str
    reviewer_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


__all__ = [
    "HATE3_LABELS",
    "HARASS_TYPES",
    "TARGET_GROUPS",
    "SEVERITY_LEVELS",
    "Platform",
    "Band",
    "Category",
    "ActionName",
    "PostRecord",
    "RationaleSpan",
    "ScoreRecord",
    "Scorer",
    "RouterDecision",
    "ReasonerOutput",
    "SignalName",
    "AggregatorSignal",
    "Decision",
    "ModerationResult",
    "ReviewDecision",
    "Appeal",
    "AuditRecord",
    "utcnow",
]
