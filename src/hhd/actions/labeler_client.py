"""HTTP client for the Skyware labeler bridge (labeler/ in this repo).

Only ``warn`` and ``hide`` are ever sent; the system never deletes on Bluesky.
"""

from __future__ import annotations

import logging

import httpx

from hhd.schemas import ModerationResult

log = logging.getLogger(__name__)

LABEL_ACTIONS: frozenset[str] = frozenset({"warn", "hide"})


class LabelerClient:
    """Implements the ``ActionSink`` protocol for Bluesky posts."""

    def __init__(
        self,
        base_url: str,
        token: str | None,
        timeout_s: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {token}"} if token else {},
            transport=transport,
        )

    def _post(self, payload: dict) -> dict:
        resp = self._client.post("/label", json=payload)
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def apply(self, result: ModerationResult) -> None:
        action = result.system_decision.action
        if result.post.platform != "bluesky" or action not in LABEL_ACTIONS:
            return
        if not result.post.uri:
            log.warning("labeler: post %s has no uri; skipping label", result.post.post_id)
            return
        self._post({"uri": result.post.uri, "cid": result.post.cid, "label": action})

    def negate(self, uri: str, label: str, cid: str | None = None) -> None:
        self._post({"uri": uri, "cid": cid, "label": label, "negate": True})

    def close(self) -> None:
        self._client.close()


__all__ = ["LabelerClient", "LABEL_ACTIONS"]
