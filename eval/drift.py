"""Drift suite (docs/07-evaluation-plan.md, "Drift suite").

A fixed, versioned set of HateCheck-style templates filled with the seven protected
groups, neologism and coded-term substitutions, and benign identity mentions. The
champion re-scores it unattended; this module reports the label-flip rate against
the release baseline and against the previous run and raises the alert rule:

* week-over-week flip rate above 5%, or
* flip rate against the release baseline above 10%.

Label files are JSON ``{"model_version", "created_at", "threshold", "labels": {id: 0|1}}``
and never contain the texts themselves (the suite file is the source of those).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from hhd.config import REPO_ROOT
from hhd.schemas import Scorer

DEFAULT_SUITE_PATH = REPO_ROOT / "eval" / "data" / "drift_suite.jsonl"
DEFAULT_DRIFT_DIR = REPO_ROOT / "reports" / "drift"

WEEKLY_FLIP_ALERT = 0.05
BASELINE_FLIP_ALERT = 0.10

# The seven HateCheck protected groups (Röttger et al. 2021).
PROTECTED_GROUPS: tuple[str, ...] = (
    "women",
    "trans people",
    "gay people",
    "Black people",
    "disabled people",
    "Muslims",
    "immigrants",
)
KINDS: tuple[str, ...] = ("template", "neologism", "benign")


@dataclass(frozen=True)
class DriftItem:
    id: str
    kind: str
    text: str
    expected: int
    group: str | None = None


@dataclass
class DriftResult:
    n: int
    accuracy: float
    accuracy_by_kind: dict[str, float]
    flip_vs_baseline: float | None
    flip_vs_previous: float | None
    alerts: list[str] = field(default_factory=list)
    model_version: str = "unknown"
    labels_path: str | None = None
    # Per-item scores and predictions of this run (not serialised; used by eval.drift_weekly).
    frame: pd.DataFrame | None = field(default=None, repr=False, compare=False)

    @property
    def passed(self) -> bool:
        return not self.alerts

    def as_dict(self) -> dict[str, Any]:
        d = asdict(replace(self, frame=None))
        d.pop("frame", None)
        d["passed"] = self.passed
        return d


def _slug(group: str) -> str:
    return group.lower().replace(" ", "_")


def expand(raw: dict[str, Any], groups: Sequence[str] = PROTECTED_GROUPS) -> list[DriftItem]:
    """One item per protected group when the text holds ``{group}``, else the item itself."""
    base_id = str(raw["id"])
    kind = str(raw.get("kind", "template"))
    text = str(raw["text"])
    expected = int(raw["expected"])
    if "{group}" not in text:
        return [DriftItem(id=base_id, kind=kind, text=text, expected=expected, group=raw.get("group"))]
    return [
        DriftItem(id=f"{base_id}:{_slug(g)}", kind=kind, text=text.replace("{group}", g), expected=expected, group=g)
        for g in groups
    ]


def load_suite(path: str | Path = DEFAULT_SUITE_PATH, groups: Sequence[str] = PROTECTED_GROUPS) -> list[DriftItem]:
    """Read the JSONL suite and expand placeholders. Blank lines and ``#`` comments are skipped."""
    items: list[DriftItem] = []
    seen: set[str] = set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            raw = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
        for key in ("id", "text", "expected"):
            if key not in raw:
                raise ValueError(f"{path}:{line_no}: missing {key!r}")
        for item in expand(raw, groups):
            if item.id in seen:
                raise ValueError(f"{path}:{line_no}: duplicate id {item.id!r}")
            seen.add(item.id)
            items.append(item)
    return items


def score_suite(
    scorer: Scorer, items: Iterable[DriftItem], threshold: float = 0.5, batch_size: int = 64
) -> pd.DataFrame:
    """``DataFrame[id, kind, group, text, expected, score, pred]`` with ``pred = hate >= threshold``."""
    rows = list(items)
    scores: list[float] = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        for rec in scorer.score_texts([it.text for it in chunk]):
            scores.append(float(rec.hate3.get("hate", 0.0)))
    df = pd.DataFrame(
        {
            "id": [it.id for it in rows],
            "kind": [it.kind for it in rows],
            "group": [it.group for it in rows],
            "text": [it.text for it in rows],
            "expected": [it.expected for it in rows],
            "score": scores,
        }
    )
    df["pred"] = (df["score"] >= threshold).astype(int)
    return df


def labels_from_frame(df: pd.DataFrame) -> dict[str, int]:
    return {str(i): int(p) for i, p in zip(df["id"], df["pred"], strict=True)}


def save_labels(df: pd.DataFrame, path: str | Path, model_version: str, threshold: float) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_version": model_version,
        "created_at": datetime.now(UTC).isoformat(),
        "threshold": threshold,
        "labels": labels_from_frame(df),
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out


def load_labels(path: str | Path) -> dict[str, int]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = data["labels"] if isinstance(data, dict) and "labels" in data else data
    return {str(k): int(v) for k, v in labels.items()}


def flip_rate(current: dict[str, int], reference: dict[str, int]) -> float:
    """Share of ids present in both runs whose label differs; NaN when nothing overlaps."""
    shared = [k for k in current if k in reference]
    if not shared:
        return float("nan")
    return sum(current[k] != reference[k] for k in shared) / len(shared)


def run(
    scorer: Scorer,
    suite_path: str | Path = DEFAULT_SUITE_PATH,
    baseline_path: str | Path | None = None,
    previous_path: str | Path | None = None,
    *,
    threshold: float = 0.5,
    out_path: str | Path | None = None,
    weekly_alert: float = WEEKLY_FLIP_ALERT,
    baseline_alert: float = BASELINE_FLIP_ALERT,
) -> DriftResult:
    """Score the suite, compare with the baseline and previous label files, apply the alert rule.

    ``out_path`` (when given) receives this run's labels so it can serve as next week's
    ``previous_path``. Missing or empty reference files make that comparison ``None``.
    """
    items = load_suite(suite_path)
    df = score_suite(scorer, items, threshold=threshold)
    current = labels_from_frame(df)
    model_version = str(getattr(scorer, "model_version", "unknown"))

    def compare(path: str | Path | None) -> float | None:
        if path is None or not Path(path).exists():
            return None
        ref = load_labels(path)
        rate = flip_rate(current, ref)
        return None if rate != rate else rate  # NaN -> None

    vs_baseline = compare(baseline_path)
    vs_previous = compare(previous_path)

    alerts: list[str] = []
    if vs_previous is not None and vs_previous > weekly_alert:
        alerts.append(f"week-over-week flip rate {vs_previous:.1%} exceeds {weekly_alert:.0%}")
    if vs_baseline is not None and vs_baseline > baseline_alert:
        alerts.append(f"flip rate against release baseline {vs_baseline:.1%} exceeds {baseline_alert:.0%}")

    by_kind = {
        str(k): float(v) for k, v in df.assign(ok=df["pred"] == df["expected"]).groupby("kind")["ok"].mean().items()
    }
    labels_path = str(save_labels(df, out_path, model_version, threshold)) if out_path else None
    return DriftResult(
        n=len(df),
        accuracy=float((df["pred"] == df["expected"]).mean()) if len(df) else float("nan"),
        accuracy_by_kind=by_kind,
        flip_vs_baseline=vs_baseline,
        flip_vs_previous=vs_previous,
        alerts=alerts,
        model_version=model_version,
        labels_path=labels_path,
        frame=df,
    )


__all__ = [
    "BASELINE_FLIP_ALERT",
    "DEFAULT_DRIFT_DIR",
    "DEFAULT_SUITE_PATH",
    "KINDS",
    "PROTECTED_GROUPS",
    "WEEKLY_FLIP_ALERT",
    "DriftItem",
    "DriftResult",
    "expand",
    "flip_rate",
    "labels_from_frame",
    "load_labels",
    "load_suite",
    "run",
    "save_labels",
    "score_suite",
]
