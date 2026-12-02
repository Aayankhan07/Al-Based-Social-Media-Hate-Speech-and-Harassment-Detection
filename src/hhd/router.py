"""Stage 4: confidence router.

Maps a ``ScoreRecord`` to a band using ``score.risk`` and a threshold row chosen
by the score's top target group. Rows come from ``config/thresholds.yaml``
(``default`` plus optional per-target overrides); missing keys fall back to
the default row, which itself falls back to ``Settings.threshold_*``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from hhd.config import Settings
from hhd.schemas import Band, RouterDecision, ScoreRecord

THRESHOLD_KEYS: tuple[str, ...] = ("low", "high", "strict")


def load_thresholds(path: str | Path) -> dict[str, dict[str, float]]:
    """Read the thresholds YAML; returns ``{}`` when the file is missing or empty."""
    p = Path(path)
    if not p.exists():
        return {}
    raw: Any = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"thresholds file {p} must be a mapping of group -> {{low, high, strict}}")
    out: dict[str, dict[str, float]] = {}
    for group, row in raw.items():
        if not isinstance(row, dict):
            raise ValueError(f"thresholds row for {group!r} must be a mapping")
        out[str(group)] = {str(k): float(v) for k, v in row.items() if k in THRESHOLD_KEYS}
    return out


class Router:
    """Confidence router: ``pass`` below ``low``, ``auto_label`` at or above ``high``, else ``escalate``."""

    def __init__(self, settings: Settings, thresholds: dict[str, dict[str, float]] | None = None) -> None:
        self.settings = settings
        loaded = thresholds if thresholds is not None else load_thresholds(settings.thresholds_path)
        base = {"low": settings.threshold_low, "high": settings.threshold_high, "strict": settings.threshold_strict}
        default = dict(base, **loaded.get("default", {}))
        self.thresholds: dict[str, dict[str, float]] = {"default": default}
        for group, row in loaded.items():
            if group != "default":
                self.thresholds[group] = dict(row)
        self._validate()

    def _validate(self) -> None:
        for group, row in self.thresholds.items():
            full = self.row(group)
            if not 0.0 <= full["low"] <= full["high"] <= 1.0:
                raise ValueError(f"thresholds for {group!r} must satisfy 0 <= low <= high <= 1, got {row}")

    def row(self, target_group: str) -> dict[str, float]:
        """Effective thresholds for a target group (override merged over default)."""
        return dict(self.thresholds["default"], **self.thresholds.get(target_group, {}))

    def _row_name(self, target_group: str) -> str:
        return target_group if target_group in self.thresholds else "default"

    def strict_threshold(self, target_group: str = "none") -> float:
        return self.row(target_group)["strict"]

    def strict_met(self, score: ScoreRecord) -> bool:
        return score.risk >= self.strict_threshold(score.top_target)

    def route(self, score: ScoreRecord) -> RouterDecision:
        group = score.top_target
        name = self._row_name(group)
        row = self.row(group)
        risk = float(score.risk)
        band: Band
        if risk < row["low"]:
            band = "pass"
            reason = f"risk {risk:.3f} < {name}.low {row['low']:.2f}"
        elif risk >= row["high"]:
            band = "auto_label"
            reason = f"risk {risk:.3f} >= {name}.high {row['high']:.2f}"
        else:
            band = "escalate"
            reason = f"{name}.low {row['low']:.2f} <= risk {risk:.3f} < {name}.high {row['high']:.2f}"
        return RouterDecision(
            post_id=score.post_id,
            band=band,
            score=risk,
            threshold_low=row["low"],
            threshold_high=row["high"],
            target_group=group,
            reason=reason,
        )


__all__ = ["Router", "load_thresholds", "THRESHOLD_KEYS"]
