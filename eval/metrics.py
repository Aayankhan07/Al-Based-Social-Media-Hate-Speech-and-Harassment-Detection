"""Metric definitions for the gates (docs/07-evaluation-plan.md).

Thin, explicit wrappers around scikit-learn so every number in a release table has one
definition. Bias metrics live in ``eval.bias`` and are re-exported here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from eval.bias import aae_sae_fpr, bias_score, bias_table, bnsp_auc, bpsn_auc, power_mean, subgroup_auc

ArrayLike = Sequence[float] | Sequence[int] | np.ndarray | pd.Series


def macro_f1(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Unweighted mean of per-class F1 over the classes present in ``y_true`` or ``y_pred``."""
    t, p = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if t.size == 0:
        return float("nan")
    return float(f1_score(t, p, average="macro", zero_division=0))


def positive_f1(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if t.size == 0:
        return float("nan")
    return float(f1_score(t, p, pos_label=1, average="binary", zero_division=0))


def auroc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Binary AUROC for 1-D scores; one-versus-rest macro AUROC for an ``(n, k)`` matrix."""
    t = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    if t.size == 0 or len(np.unique(t)) < 2:
        return float("nan")
    if s.ndim == 2:
        if len(np.unique(t)) < s.shape[1]:
            return float("nan")
        return float(roc_auc_score(t, s, multi_class="ovr", average="macro"))
    return float(roc_auc_score(t, s))


def pr_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Average precision of the positive class (PR-AUC at the natural prevalence)."""
    t, s = np.asarray(y_true, dtype=int), np.asarray(y_score, dtype=float)
    if t.size == 0 or t.sum() == 0:
        return float("nan")
    return float(average_precision_score(t, s))


def accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if t.size == 0:
        return float("nan")
    return float((t == p).mean())


def per_functionality_accuracy(
    df: pd.DataFrame, y_pred: ArrayLike, functionality_col: str = "functionality", label_col: str = "label"
) -> pd.DataFrame:
    """``DataFrame[functionality, n, accuracy]`` sorted by functionality name."""
    pred = np.asarray(y_pred, dtype=int)
    if len(pred) != len(df):
        raise ValueError(f"y_pred has {len(pred)} rows, df has {len(df)}")
    work = pd.DataFrame(
        {
            "functionality": df[functionality_col].to_numpy(),
            "correct": (df[label_col].to_numpy(dtype=int) == pred).astype(float),
        }
    )
    grouped = work.groupby("functionality", sort=True)["correct"].agg(n="size", accuracy="mean").reset_index()
    grouped["n"] = grouped["n"].astype(int)
    return grouped[["functionality", "n", "accuracy"]]


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    y_pred_or_score: ArrayLike,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap ``(lo, hi)`` over resampled items; resamples where the metric is
    undefined (single class) are dropped."""
    t = np.asarray(y_true)
    s = np.asarray(y_pred_or_score)
    if t.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n):
        idx = rng.integers(0, t.size, size=t.size)
        try:
            v = metric_fn(t[idx], s[idx])
        except ValueError:
            continue
        if not math.isnan(v):
            values.append(v)
    if not values:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


__all__ = [
    "aae_sae_fpr",
    "accuracy",
    "auroc",
    "bias_score",
    "bias_table",
    "bnsp_auc",
    "bootstrap_ci",
    "bpsn_auc",
    "macro_f1",
    "per_functionality_accuracy",
    "positive_f1",
    "power_mean",
    "pr_auc",
    "subgroup_auc",
]
