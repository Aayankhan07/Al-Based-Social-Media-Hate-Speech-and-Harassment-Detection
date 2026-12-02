"""Bluesky label vocabulary (policy/policy.md section 10) and the mapping from a
decision to the label values it implies.

Label values are the categories, not the actions: ``hate-speech``,
``harassment``, ``pile-on`` and ``repeat-targeting``. Every definition declares
``defaultSetting: warn`` (labeler/src/labels.ts); ``hide`` exists only as a
per-user override, so the pipeline's ``hide`` action emits the same label value
as ``warn``. ``pile-on`` and ``repeat-targeting`` are emitted only after a
reviewer confirms them.
"""

from __future__ import annotations

from hhd.schemas import Decision

LABEL_VALUES: tuple[str, ...] = ("hate-speech", "harassment", "pile-on", "repeat-targeting")
LABEL_ACTIONS: frozenset[str] = frozenset({"warn", "hide"})
_SIGNAL_LABELS = {"R5": "pile-on", "R6": "repeat-targeting"}


def label_values_for(decision: Decision, *, reviewer_confirmed: bool = False) -> set[str]:
    """Label values a decision should leave on its subject."""
    if decision.action not in LABEL_ACTIONS or decision.category not in ("hate", "harassment"):
        return set()
    clause = decision.policy_clause.upper()
    signal = _SIGNAL_LABELS.get(clause[:2])
    if signal is not None:
        # Thread-level signals need a human before they become public labels.
        return {"harassment", signal} if reviewer_confirmed else {"harassment"}
    return {"hate-speech" if decision.category == "hate" else "harassment"}


def restriction_for(decision: Decision, platform: str, discord_strict_action: str = "delete") -> tuple[str, str | None]:
    """(restriction, ISO 8601 duration) recorded in the audit log for a decision."""
    action = decision.action
    if action == "none":
        return "none", None
    if platform == "discord":
        if action in ("warn", "hide"):
            return "discord:flag", None
        if action == "timeout" or (action == "delete" and discord_strict_action == "timeout"):
            return "discord:timeout", "PT1H"
        return "discord:delete", None
    values = sorted(label_values_for(decision)) or ["unlabelled"]
    return "label:" + "+".join(values) + " (default warn)", None


__all__ = ["LABEL_VALUES", "LABEL_ACTIONS", "label_values_for", "restriction_for"]
