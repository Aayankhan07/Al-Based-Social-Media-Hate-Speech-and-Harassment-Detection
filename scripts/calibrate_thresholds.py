"""Calibrate the router thresholds per target group on the validation split.

The router (``src/hhd/router.py``) passes a post below ``low``, auto-labels it at or above
``high`` and allows platform actions at or above ``strict``. This script picks those three
numbers from data instead of by hand:

- ``low``: the largest threshold that still keeps at least ``--pass-recall`` (default 98%)
  of harmful posts at or above it, so the pass band lets few harmful posts through;
- ``high``: the smallest threshold whose auto-label precision is at least ``--high-precision``
  (default 0.95);
- ``strict``: the smallest threshold whose precision is at least ``--strict-precision``
  (default 0.99).

A post counts as harmful when ``hate3`` is hate or offensive, or ``toxic`` >= 0.5. Rows are
grouped by the scorer's top target group; a group gets its own row only with at least
``--min-n`` scored rows and ``--min-pos`` harmful ones, otherwise it uses ``default``.
Validation data only: HateCheck and test splits never set thresholds (docs/05 section 3).

    python scripts/calibrate_thresholds.py --scorer multihead --val data/processed/val.parquet
    python scripts/calibrate_thresholds.py --scorer multihead --write   # updates config/thresholds.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_VAL = REPO_ROOT / "data" / "processed" / "val.parquet"
DEFAULT_OUT = REPO_ROOT / "config" / "thresholds.yaml"


def harmful_labels(frame: pd.DataFrame) -> pd.Series:
    """1 for harmful, 0 for not, NaN when neither ``hate3`` nor ``toxic`` is labelled."""
    hate3 = frame["hate3"] if "hate3" in frame.columns else pd.Series([None] * len(frame), index=frame.index)
    toxic = frame["toxic"] if "toxic" in frame.columns else pd.Series([np.nan] * len(frame), index=frame.index)
    y = pd.Series(np.nan, index=frame.index)
    y[toxic.notna()] = (toxic[toxic.notna()].astype(float) >= 0.5).astype(float)
    known = hate3.notna()
    y[known] = hate3[known].isin(["hate", "offensive"]).astype(float)
    return y


def pick_thresholds(
    scores: np.ndarray,
    y: np.ndarray,
    *,
    pass_recall: float = 0.98,
    high_precision: float = 0.95,
    strict_precision: float = 0.99,
) -> dict[str, float]:
    """Thresholds from one group's scores and 0/1 labels (see module docstring)."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    pos = max(int(y.sum()), 1)
    low = 0.01
    for t in grid:
        if (y[scores >= t].sum() / pos) >= pass_recall:
            low = float(t)
    def precise(target: float) -> float:
        for t in grid:
            flagged = scores >= t
            if flagged.sum() >= 5 and y[flagged].mean() >= target:
                return float(t)
        return 0.99

    high = max(precise(high_precision), low)
    strict = max(precise(strict_precision), high)
    return {"low": round(low, 2), "high": round(high, 2), "strict": round(strict, 2)}


def calibrate(
    frame: pd.DataFrame,
    scores: np.ndarray,
    groups: list[str],
    *,
    min_n: int = 300,
    min_pos: int = 50,
    **kwargs: float,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Return the thresholds mapping and a per-group summary table."""
    y = harmful_labels(frame).to_numpy()
    keep = ~np.isnan(y)
    y, s, g = y[keep].astype(int), np.asarray(scores)[keep], np.asarray(groups, dtype=object)[keep]
    out = {"default": pick_thresholds(s, y, **kwargs)}
    rows = [{"group": "default", "n": len(y), "positives": int(y.sum()), **out["default"]}]
    for group in sorted(set(g) - {"none"}):
        m = g == group
        if m.sum() < min_n or y[m].sum() < min_pos:
            rows.append({"group": group, "n": int(m.sum()), "positives": int(y[m].sum()), "low": None,
                         "high": None, "strict": None})  # fmt: skip
            continue
        out[group] = pick_thresholds(s[m], y[m], **kwargs)
        rows.append({"group": group, "n": int(m.sum()), "positives": int(y[m].sum()), **out[group]})
    return out, pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scorer", default="multihead", help="eval.run scorer key (multihead, hf, fake, ...)")
    ap.add_argument("--val", type=Path, default=DEFAULT_VAL)
    ap.add_argument("--max-rows", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-n", type=int, default=300)
    ap.add_argument("--min-pos", type=int, default=50)
    ap.add_argument("--pass-recall", type=float, default=0.98)
    ap.add_argument("--high-precision", type=float, default=0.95)
    ap.add_argument("--strict-precision", type=float, default=0.99)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--write", action="store_true", help="write --out (default: print only)")
    args = ap.parse_args(argv)

    from eval.run import build_scorer
    from hhd.config import get_settings

    frame = pd.read_parquet(args.val)
    frame = frame[~frame["source"].astype(str).str.contains(r"\+", regex=True)]  # no augmented copies
    if args.max_rows and len(frame) > args.max_rows:
        frame = frame.sample(n=args.max_rows, random_state=args.seed)
    frame = frame.reset_index(drop=True)
    scorer = build_scorer(args.scorer, get_settings())
    records = []
    texts = frame["text"].astype(str).tolist()
    for i in range(0, len(texts), 64):
        records.extend(scorer.score_texts(texts[i : i + 64]))
    scores = np.array([r.risk for r in records], dtype=float)
    groups = [r.top_target for r in records]
    thresholds, table = calibrate(
        frame,
        scores,
        groups,
        min_n=args.min_n,
        min_pos=args.min_pos,
        pass_recall=args.pass_recall,
        high_precision=args.high_precision,
        strict_precision=args.strict_precision,
    )
    print(table.to_string(index=False))
    text = (
        f"# Calibrated by scripts/calibrate_thresholds.py on {args.val.name} with scorer "
        f"{getattr(scorer, 'model_version', args.scorer)}\n"
        f"# pass recall {args.pass_recall}, high precision {args.high_precision}, "
        f"strict precision {args.strict_precision}\n" + yaml.safe_dump(thresholds, sort_keys=False)
    )
    if args.write:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
