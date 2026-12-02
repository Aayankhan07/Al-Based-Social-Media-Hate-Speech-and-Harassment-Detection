"""Cascade evaluation helpers: label mapping for reasoner answers and a ``CascadeScorer``.

Label mapping (one definition used by the reasoner eval, the ablation and the gates):

* reasoner -> ``hate3``: ``hate`` when the category is ``hate``, or when the post violates
  the policy and the target list names a protected attribute (an R4 identity attack on a
  person through a protected attribute is hate in the HateXplain and HateCheck sense);
  ``offensive`` for ``harassment`` and ``offensive``; ``normal`` otherwise.
* per dataset: HateXplain uses the 3-class index; HateCheck counts ``hate`` as hateful
  (as Gate 2 does with the encoder's ``pred_hate``); OLID counts anything but ``normal``
  as offensive (Gate 1's ``pred_not_normal``).

``CascadeScorer`` wraps any encoder ``Scorer``: posts the router sends to ``escalate`` are
re-scored from the reasoner's decision, so the gates (``python -m eval.run --cascade``)
measure the cascade's final decision, which is what Gate 2 asks for with the reasoner in the loop.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from eval.llm_cache import CachedReasoner
from hhd.router import Router
from hhd.schemas import HARASS_TYPES, HATE3_LABELS, TARGET_GROUPS, ReasonerOutput, Scorer, ScoreRecord

log = logging.getLogger(__name__)

PROTECTED_TARGETS = frozenset(TARGET_GROUPS) - {"none", "other"}
HATE3_INDEX = {name: i for i, name in enumerate(HATE3_LABELS)}
_HATE_IDX = HATE3_INDEX["hate"]
_NORMAL_IDX = HATE3_INDEX["normal"]
_CLAUSE_HARASS = {"R1": "insult", "R2": "threat", "R3": "sexual_harassment", "R4": "identity_attack"}

# Evaluation sets and their task: "hate3" (3-class), "hate" (hateful vs not), "offensive".
TASKS: dict[str, str] = {"hatexplain": "hate3", "hatecheck": "hate", "olid": "offensive"}


def reasoner_hate3(out: ReasonerOutput) -> str:
    if out.category == "hate" or (out.violation and any(t in PROTECTED_TARGETS for t in out.target)):
        return "hate"
    if out.category in ("harassment", "offensive"):
        return "offensive"
    return "normal"


def task_pred_from_hate3_index(task: str, idx: int) -> int:
    if task == "hate3":
        return int(idx)
    if task == "hate":
        return int(idx == _HATE_IDX)
    if task == "offensive":
        return int(idx != _NORMAL_IDX)
    raise ValueError(f"unknown task {task!r}")


def llm_pred(task: str, out: ReasonerOutput) -> int:
    return task_pred_from_hate3_index(task, HATE3_INDEX[reasoner_hate3(out)])


def encoder_pred(task: str, rec: ScoreRecord) -> int:
    probs = [float(rec.hate3.get(name, 0.0)) for name in HATE3_LABELS]
    return task_pred_from_hate3_index(task, int(np.argmax(probs)))


def reasoner_score_record(base: ScoreRecord, out: ReasonerOutput) -> ScoreRecord:
    """A ``ScoreRecord`` whose argmax reproduces the reasoner's decision.

    The decided ``hate3`` class gets ``0.5 + 0.5 * confidence`` (always the argmax) and the
    other two share the rest; harassment types, targets and severity follow the answer.
    """
    decided = reasoner_hate3(out)
    mass = 0.5 + 0.5 * float(out.confidence)
    rest = (1.0 - mass) / 2.0
    hate3 = {name: (mass if name == decided else rest) for name in HATE3_LABELS}
    harass = {k: 0.0 for k in HARASS_TYPES}
    if decided != "normal" and out.policy_clause in _CLAUSE_HARASS:
        harass[_CLAUSE_HARASS[out.policy_clause]] = mass
    targets = [t for t in out.target if t in TARGET_GROUPS] or ["none"]
    target = {k: (0.9 if k == targets[0] else 0.0) for k in TARGET_GROUPS}
    severity = {str(i): (1.0 if i == out.severity else 0.0) for i in range(4)}
    return ScoreRecord(
        post_id=base.post_id,
        model_version=base.model_version,
        hate3=hate3,
        toxic=mass if decided != "normal" else 1.0 - mass,
        harass_type=harass,
        target=target,
        severity=severity,
        rationale=[],
        latency_ms=(base.latency_ms or 0.0) + float(out.latency_ms or 0.0),
    )


def escalate_mask(risk: Sequence[float], low: float, high: float) -> np.ndarray:
    """The router's escalate band ``low <= risk < high`` for a single global threshold row."""
    r = np.asarray(risk, dtype=float)
    return (r >= low) & (r < high)


class CascadeScorer:
    """Encoder decides outside the escalation band; the cached reasoner decides inside it.

    When the reasoner cannot answer (quota stopped, error), the encoder's score is kept and
    the post is counted in ``llm_missing``.
    """

    def __init__(self, encoder: Scorer, reasoner: CachedReasoner, router: Router):
        self.encoder = encoder
        self.reasoner = reasoner
        self.router = router
        row = router.row("default")
        self.model_version = (
            f"cascade[{getattr(encoder, 'model_version', 'encoder')}+{reasoner.label}"
            f"@{row['low']:.2f}-{row['high']:.2f}]"
        )
        self.n_scored = 0
        self.n_escalated = 0
        self.llm_missing = 0

    @property
    def escalation_rate(self) -> float:
        return self.n_escalated / self.n_scored if self.n_scored else float("nan")

    def score_texts(self, texts: list[str]) -> list[ScoreRecord]:
        recs = self.encoder.score_texts(texts)
        out: list[ScoreRecord] = []
        for text, rec in zip(texts, recs, strict=True):
            self.n_scored += 1
            if self.router.route(rec).band != "escalate":
                out.append(rec)
                continue
            self.n_escalated += 1
            llm = self.reasoner.judge_text(text)
            if llm is None:
                self.llm_missing += 1
                out.append(rec)
                continue
            out.append(reasoner_score_record(rec, llm.output))
        return out


__all__ = [
    "PROTECTED_TARGETS",
    "TASKS",
    "CascadeScorer",
    "encoder_pred",
    "escalate_mask",
    "llm_pred",
    "reasoner_hate3",
    "reasoner_score_record",
    "task_pred_from_hate3_index",
]
