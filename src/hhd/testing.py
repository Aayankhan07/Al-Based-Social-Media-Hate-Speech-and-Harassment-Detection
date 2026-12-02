"""Deterministic fakes shared by tests, the demo seeder and the eval harness.

Marker conventions (never real slurs): a text containing ``[hate]`` scores as
hate, ``[insult]`` as insult harassment, ``[threat]`` as threat, ``[sexual]``
as sexual harassment, ``[identity]`` as identity attack, ``[group:religion]``
sets the target group; ``[maybe]`` yields a mid-band score for router tests.
"""

from __future__ import annotations

import re

from hhd.schemas import HARASS_TYPES, HATE3_LABELS, TARGET_GROUPS, RationaleSpan, ScoreRecord

_TARGET_RE = re.compile(r"\[group:([a-z_]+)\]")


class FakeScorer:
    """Implements the ``Scorer`` protocol with marker-driven scores."""

    model_version = "fake-0.0.1"

    def score_texts(self, texts: list[str]) -> list[ScoreRecord]:
        return [self._score(i, t) for i, t in enumerate(texts)]

    def _score(self, idx: int, text: str) -> ScoreRecord:
        low = text.lower()
        hate = 0.97 if "[hate]" in low else 0.02
        if "[maybe]" in low:
            hate = 0.60
        harass = {k: 0.02 for k in HARASS_TYPES}
        if "[insult]" in low:
            harass["insult"] = 0.95
        if "[threat]" in low:
            harass["threat"] = 0.96
        if "[sexual]" in low:
            harass["sexual_harassment"] = 0.94
        if "[identity]" in low:
            harass["identity_attack"] = 0.93
        target = {k: 0.01 for k in TARGET_GROUPS}
        m = _TARGET_RE.search(low)
        if m and m.group(1) in TARGET_GROUPS:
            target[m.group(1)] = 0.9
        elif hate > 0.5 or harass["identity_attack"] > 0.5:
            target["other"] = 0.7
        else:
            target["none"] = 0.9
        top = max(hate, max(harass.values()))
        sev = 3 if "[threat]" in low else 2 if top > 0.9 else 1 if top > 0.5 else 0
        severity = {str(i): (0.9 if i == sev else 0.0333) for i in range(4)}
        offensive = 0.3 if top > 0.5 and hate < 0.5 else 0.02
        normal = max(0.0, 1.0 - hate - offensive)
        hate3 = dict(zip(HATE3_LABELS, (hate, offensive, normal), strict=True))
        spans = [RationaleSpan(start=mm.start(), end=mm.end(), score=0.9) for mm in re.finditer(r"\[[a-z:_]+\]", low)]
        return ScoreRecord(
            post_id=str(idx),
            model_version=self.model_version,
            hate3=hate3,
            toxic=max(hate, max(harass.values())),
            harass_type=harass,
            target=target,
            severity=severity,
            rationale=spans,
            latency_ms=0.1,
        )


__all__ = ["FakeScorer"]
