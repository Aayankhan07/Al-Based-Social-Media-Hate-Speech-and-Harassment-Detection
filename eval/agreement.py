"""Krippendorff's alpha for annotator agreement (docs/09-annotation-guidelines.md, section 8).

``krippendorff_alpha(data, level)`` takes reliability data as a coders x units matrix (lists or
an array, missing values as ``None`` / ``NaN``) and returns alpha for the ``nominal``,
``ordinal``, ``interval`` or ``ratio`` level, following Krippendorff (2011), "Computing
Krippendorff's Alpha-Reliability": a coincidence matrix over pairable values, observed
disagreement against expected disagreement. Units with fewer than two values are skipped.

No dependency beyond numpy; values may be numbers or strings (strings only for ``nominal``).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

LEVELS: tuple[str, ...] = ("nominal", "ordinal", "interval", "ratio")


def _missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(np.isnan(v))
    except (TypeError, ValueError):
        return False


def units_from_matrix(data: Sequence[Sequence[Any]] | np.ndarray) -> list[list[Any]]:
    """Coders x units matrix -> list of value lists per unit (missing values dropped)."""
    rows = [list(r) for r in data]
    if not rows:
        return []
    n_units = max(len(r) for r in rows)
    units: list[list[Any]] = []
    for u in range(n_units):
        vals = [r[u] for r in rows if u < len(r) and not _missing(r[u])]
        units.append(vals)
    return units


def units_from_records(records: Iterable[Mapping[str, Any]], unit: str, value: str) -> list[list[Any]]:
    """Long format (one row per unit and annotator) -> list of value lists per unit."""
    by_unit: dict[Hashable, list[Any]] = {}
    for r in records:
        v = r.get(value)
        if _missing(v):
            continue
        by_unit.setdefault(r[unit], []).append(v)
    return list(by_unit.values())


def _delta2(values: np.ndarray, n_c: np.ndarray, level: str) -> np.ndarray:
    k = len(values)
    if level == "nominal":
        return 1.0 - np.eye(k)
    v = values.astype(float)
    if level == "interval":
        return (v[:, None] - v[None, :]) ** 2
    if level == "ratio":
        s = v[:, None] + v[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = ((v[:, None] - v[None, :]) / s) ** 2
        return np.nan_to_num(d)
    if level == "ordinal":
        cum = np.cumsum(n_c)
        d = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                lo, hi = min(i, j), max(i, j)
                between = cum[hi] - (cum[lo - 1] if lo > 0 else 0.0)
                d[i, j] = (between - (n_c[i] + n_c[j]) / 2.0) ** 2
        return d
    raise ValueError(f"level must be one of {LEVELS}, got {level!r}")


def alpha_from_units(units: Sequence[Sequence[Any]], level: str = "nominal") -> float:
    """Alpha from per-unit value lists. NaN when there are no pairable values or no variation
    at all (every coder used the same single value), where alpha is 0/0."""
    pairable = [list(u) for u in units if len(u) >= 2]
    if not pairable:
        return float("nan")
    if level == "nominal":
        values = sorted({v for u in pairable for v in u}, key=lambda x: (str(type(x)), x))
    else:
        values = sorted({float(v) for u in pairable for v in u})
        pairable = [[float(v) for v in u] for u in pairable]
    index = {v: i for i, v in enumerate(values)}
    k = len(values)
    if k < 2:
        return float("nan")  # no variation: alpha is undefined (0/0)
    o = np.zeros((k, k))
    for u in pairable:
        m = len(u)
        counts = np.zeros(k)
        for v in u:
            counts[index[v]] += 1
        # Pairs (i, j), i != j, within the unit, each weighted 1 / (m - 1).
        o += (np.outer(counts, counts) - np.diag(counts)) / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    d2 = _delta2(np.asarray(values, dtype=object if level == "nominal" else float), n_c, level)
    observed = (o * d2).sum()
    expected = (np.outer(n_c, n_c) * d2).sum()
    if expected == 0:
        return float("nan")
    return float(1.0 - (n - 1) * observed / expected)


def krippendorff_alpha(data: Sequence[Sequence[Any]] | np.ndarray, level: str = "nominal") -> float:
    """Alpha for a coders x units matrix (``None`` / ``NaN`` = missing)."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    return alpha_from_units(units_from_matrix(data), level)


__all__ = ["LEVELS", "alpha_from_units", "krippendorff_alpha", "units_from_matrix", "units_from_records"]
