"""HTTP client for the Skyware labeler bridge (labeler/ in this repo).

Label values are the policy categories (``hate-speech``, ``harassment``,
``pile-on``, ``repeat-targeting``; see ``hhd.actions.labels``), each declared
with ``defaultSetting: warn``. Only ``warn`` and ``hide`` decisions emit a
label; the system never deletes on Bluesky. ``reconcile`` brings a subject's
labels in line with a reviewer or appeal decision, negating any label that no
longer applies (FR-26).
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

import httpx

from hhd.actions.labels import LABEL_ACTIONS, label_values_for
from hhd.schemas import ModerationResult

log = logging.getLogger(__name__)

class LabelState(Protocol):
    def active_labels(self, uri: str) -> set[str]: ...

    def set_label(self, uri: str, label: str, active: bool) -> None: ...


class _MemoryState:
    def __init__(self) -> None:
        self._active: dict[str, set[str]] = {}

    def active_labels(self, uri: str) -> set[str]:
        return set(self._active.get(uri, set()))

    def set_label(self, uri: str, label: str, active: bool) -> None:
        bucket = self._active.setdefault(uri, set())
        if active:
            bucket.add(label)
        else:
            bucket.discard(label)


class LabelerClient:
    """Implements the ``ActionSink`` protocol for Bluesky posts."""

    def __init__(
        self,
        base_url: str,
        token: str | None,
        timeout_s: float = 5.0,
        transport: httpx.BaseTransport | None = None,
        state: LabelState | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.state: LabelState = state if state is not None else _MemoryState()
        self.emitted: list[dict[str, Any]] = []
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {token}"} if token else {},
            transport=transport,
        )

    def _post(self, payload: dict) -> dict:
        resp = self._client.post("/label", json=payload)
        resp.raise_for_status()
        self.emitted.append(payload)
        return resp.json() if resp.content else {}

    def emit(self, uri: str, label: str, cid: str | None = None) -> None:
        self._post({"uri": uri, "cid": cid, "label": label})
        self.state.set_label(uri, label, True)

    def negate(self, uri: str, label: str, cid: str | None = None) -> None:
        self._post({"uri": uri, "cid": cid, "label": label, "negate": True})
        self.state.set_label(uri, label, False)

    def apply(self, result: ModerationResult) -> None:
        if result.post.platform != "bluesky" or result.system_decision.action not in LABEL_ACTIONS:
            return
        if not result.post.uri:
            log.warning("labeler: post %s has no uri; skipping label", result.post.post_id)
            return
        active = self.state.active_labels(result.post.uri)
        for label in sorted(label_values_for(result.system_decision) - active):
            self.emit(result.post.uri, label, result.post.cid)

    def reconcile(self, uri: str, cid: str | None, desired: set[str]) -> dict[str, list[str]]:
        """Emit labels in ``desired`` that are not active and negate active ones that are not desired."""
        active = self.state.active_labels(uri)
        added = sorted(desired - active)
        removed = sorted(active - desired)
        for label in added:
            self.emit(uri, label, cid)
        for label in removed:
            self.negate(uri, label, cid)
        return {"emitted": added, "negated": removed}

    def close(self) -> None:
        self._client.close()


def offline_labeler(state: LabelState | None = None) -> LabelerClient:
    """A LabelerClient whose HTTP calls are answered in-process, for replay and drills."""
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True, "offline": True}))
    return LabelerClient("http://labeler.offline", "offline", transport=transport, state=state)


__all__ = ["LabelerClient", "LABEL_ACTIONS", "offline_labeler", "LabelState"]
