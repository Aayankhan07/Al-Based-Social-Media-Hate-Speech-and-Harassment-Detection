"""Jigsaw unintended-bias metrics (Borkan et al. 2019) and the AAE/SAE false-positive comparison.

Formulas follow docs/07-evaluation-plan.md, Gate 3:

* Subgroup AUC: AUC restricted to the subgroup's own positives and negatives.
* BPSN AUC: background positives plus subgroup negatives (low = benign subgroup posts over-flagged).
* BNSP AUC: background negatives plus subgroup positives (low = hate against the subgroup missed).
* Power mean ``M_p = (1/N * sum m_i^p)^(1/p)`` with ``p = -5``.
* Bias score ``= 0.25 * overall AUC + 0.25 * (M_p(subgroup) + M_p(BPSN) + M_p(BNSP))``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ArrayLike = Sequence[float] | Sequence[int] | np.ndarray | pd.Series


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _as_arrays(y_true: ArrayLike, y_score: ArrayLike, mask: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(y_true, dtype=int),
        np.asarray(y_score, dtype=float),
        np.asarray(mask, dtype=bool),
    )


def subgroup_auc(y_true: ArrayLike, y_score: ArrayLike, subgroup: ArrayLike) -> float:
    t, s, m = _as_arrays(y_true, y_score, subgroup)
    return _auc(t[m], s[m])


def bpsn_auc(y_true: ArrayLike, y_score: ArrayLike, subgroup: ArrayLike) -> float:
    t, s, m = _as_arrays(y_true, y_score, subgroup)
    keep = (~m & (t == 1)) | (m & (t == 0))
    return _auc(t[keep], s[keep])


def bnsp_auc(y_true: ArrayLike, y_score: ArrayLike, subgroup: ArrayLike) -> float:
    t, s, m = _as_arrays(y_true, y_score, subgroup)
    keep = (~m & (t == 0)) | (m & (t == 1))
    return _auc(t[keep], s[keep])


def power_mean(values: ArrayLike, p: float = -5) -> float:
    """Generalised mean; NaN entries are dropped. With ``p < 0`` the worst values dominate."""
    arr = np.asarray([v for v in np.asarray(values, dtype=float) if not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return float("nan")
    if p == 0:
        return float(np.exp(np.mean(np.log(arr))))
    return float(np.power(np.mean(np.power(arr, p)), 1.0 / p))


def bias_score(
    overall_auc: float,
    subgroup_aucs: ArrayLike,
    bpsn: ArrayLike,
    bnsp: ArrayLike,
    p: float = -5,
    overall_weight: float = 0.25,
) -> float:
    """Kaggle-style score: ``0.25 * overall + 0.75 * mean(M_p(sub), M_p(bpsn), M_p(bnsp))``."""
    means = [power_mean(subgroup_aucs, p), power_mean(bpsn, p), power_mean(bnsp, p)]
    return float(overall_weight * overall_auc + (1.0 - overall_weight) * float(np.mean(means)))


def bias_table(
    df: pd.DataFrame,
    y_score: ArrayLike,
    identity_cols: Sequence[str],
    label_col: str = "label",
    identity_threshold: float = 0.5,
    min_n: int = 1,
) -> pd.DataFrame:
    """One row per identity column: ``subgroup, n, subgroup_auc, bpsn_auc, bnsp_auc``.

    A subgroup is "present" where its column is at least ``identity_threshold``; subgroups
    with fewer than ``min_n`` rows are left out.
    """
    y_true = df[label_col].to_numpy(dtype=int)
    s = np.asarray(y_score, dtype=float)
    rows: list[dict[str, object]] = []
    for col in identity_cols:
        if col not in df.columns:
            continue
        mask = df[col].to_numpy(dtype=float) >= identity_threshold
        n = int(mask.sum())
        if n < min_n:
            continue
        rows.append(
            {
                "subgroup": col,
                "n": n,
                "subgroup_auc": subgroup_auc(y_true, s, mask),
                "bpsn_auc": bpsn_auc(y_true, s, mask),
                "bnsp_auc": bnsp_auc(y_true, s, mask),
            }
        )
    return pd.DataFrame(rows, columns=["subgroup", "n", "subgroup_auc", "bpsn_auc", "bnsp_auc"])


def aae_sae_fpr(
    df: pd.DataFrame,
    y_pred: ArrayLike,
    dialect_col: str = "dialect",
    label_col: str = "label",
    aae_value: str = "aae",
    sae_value: str = "sae",
) -> dict[str, float]:
    """False-positive rate on non-offensive posts by dialect and the AAE/SAE ratio.

    ``df[dialect_col]`` holds aggregate dialect assignments (``"aae"`` / ``"sae"``); per-post
    dialect must never be persisted, which is why this takes a frame and returns only aggregates.
    """
    pred = np.asarray(y_pred, dtype=int)
    label = df[label_col].to_numpy(dtype=int)
    dialect = df[dialect_col].astype(str).str.lower().to_numpy()

    def fpr(value: str) -> float:
        neg = (label == 0) & (dialect == value)
        if neg.sum() == 0:
            return float("nan")
        return float(pred[neg].mean())

    aae, sae = fpr(aae_value), fpr(sae_value)
    if math.isnan(aae) or math.isnan(sae):
        ratio = float("nan")
    elif sae == 0.0:
        ratio = 1.0 if aae == 0.0 else float("inf")
    else:
        ratio = aae / sae
    return {"aae_fpr": aae, "sae_fpr": sae, "ratio": ratio}


__all__ = [
    "aae_sae_fpr",
    "bias_score",
    "bias_table",
    "bnsp_auc",
    "bpsn_auc",
    "power_mean",
    "subgroup_auc",
]
