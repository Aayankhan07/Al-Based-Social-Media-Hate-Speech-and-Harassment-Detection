"""Platform follow-up for human decisions (reviews and appeals).

A reviewer or appeal decision replaces the system decision. On Bluesky the
labels on the subject are reconciled with the human decision: labels it no
longer supports are negated (FR-26, policy A3) and labels it adds (including
``pile-on`` and ``repeat-targeting``, which need reviewer confirmation) are
emitted. Discord actions cannot be reversed from the API process: a deleted
message is gone and a timeout expires on its own, so the outcome is recorded
and the bot's mod-log carries the note.
"""

from __future__ import annotations

import logging
from typing import Any

from hhd.actions.labels import label_values_for
from hhd.schemas import Decision, ModerationResult

log = logging.getLogger(__name__)


def apply_human_decision(result: ModerationResult, decision: Decision, labeler: Any | None) -> dict[str, Any]:
    """Bring platform state in line with ``decision``. Returns what was done."""
    post = result.post
    if post.platform != "bluesky" or not post.uri:
        return {"platform": post.platform, "emitted": [], "negated": [], "note": "no label follow-up"}
    desired = label_values_for(decision, reviewer_confirmed=True)
    if labeler is None:
        log.info("no labeler configured; label state for %s not reconciled (desired %s)", post.uri, sorted(desired))
        return {"platform": "bluesky", "emitted": [], "negated": [], "note": "labeler not configured"}
    try:
        done = labeler.reconcile(post.uri, post.cid, desired)
    except Exception as exc:  # a labeler outage must not lose the human decision
        log.exception("labeler reconcile failed for %s", post.uri)
        return {"platform": "bluesky", "emitted": [], "negated": [], "note": f"labeler error: {exc}"}
    return {"platform": "bluesky", **done, "note": "reconciled"}


__all__ = ["apply_human_decision"]
