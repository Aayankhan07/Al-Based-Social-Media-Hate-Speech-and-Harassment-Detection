"""Action matrix from policy/policy.md section 10, encoded as two pure functions.

``decide`` maps (category, severity, platform, band, strict) to an ``ActionName``;
``needs_review`` decides whether the item is queued for a human. Neither touches
I/O, so both are unit-tested cell by cell in tests/test_pipeline.py.

Policy table (section 10) and how it maps onto ``ActionName``:

| Category            | Sev | Bluesky                              | Discord                                   |
|---------------------|-----|--------------------------------------|-------------------------------------------|
| none / offensive    | any | none                                 | none                                      |
| hate / harassment   | 0-1 | none (queue until reviewer confirms) | none (queue)                              |
| hate / harassment   | 2   | warn label                           | warn (= ``flag``: mod-log message only)   |
| hate / harassment   | 3   | warn now; hide only when strict      | delete when strict, else warn (``flag``)  |

On Discord ``warn`` means the policy's ``flag``: a message in the mod-log
channel and nothing visible to the author. Enforcement happens only above the
strict threshold (policy P2, FR-27): ``decide`` returns ``delete`` there and the
Discord sink applies the server's configured strict action (``delete`` or
``timeout``, ``HHD_DISCORD_STRICT_ACTION``). Every severity 3 item is queued for
review. Nothing is ever deleted on Bluesky.
"""

from __future__ import annotations

from hhd.schemas import ActionName, Band, Category, Platform

VIOLATING: frozenset[str] = frozenset({"hate", "harassment"})
REVIEW_ACTIONS: frozenset[str] = frozenset({"hide", "delete", "timeout"})
REASONER_MIN_CONFIDENCE = 0.7
SEV2_QUEUE_CONFIDENCE = 0.8


def decide(
    category: Category,
    severity: int,
    platform: Platform,
    band: Band,
    strict_threshold_met: bool,
) -> ActionName:
    """Return the automatic action for one decision. ``dataset`` posts follow the
    Bluesky column so offline runs still show the label that would be applied."""
    if band == "pass" or category not in VIOLATING or severity <= 1:
        return "none"
    if platform == "discord":
        if severity == 2:
            return "warn"
        return "delete" if strict_threshold_met else "warn"
    # bluesky and dataset
    if severity == 2:
        return "warn"
    return "hide" if strict_threshold_met else "warn"


def needs_review(
    category: Category,
    severity: int,
    band: Band,
    action: ActionName,
    policy_clause: str = "none",
    confidence: float = 1.0,
    has_signals: bool = False,
) -> bool:
    """Queue rules from section 10 plus the H5 and C3 clauses."""
    if band == "escalate":
        return True
    if action in REVIEW_ACTIONS:
        return True
    if policy_clause.upper().startswith("H5"):
        return True
    if has_signals:
        return True
    if category in VIOLATING:
        if severity >= 3:  # policy section 10: high priority, reviewed within 24 hours
            return True
        if severity <= 1:
            return True
        if confidence < SEV2_QUEUE_CONFIDENCE:
            return True
    if confidence < REASONER_MIN_CONFIDENCE and category != "none":
        return True
    return False


__all__ = ["decide", "needs_review", "VIOLATING", "REVIEW_ACTIONS"]
