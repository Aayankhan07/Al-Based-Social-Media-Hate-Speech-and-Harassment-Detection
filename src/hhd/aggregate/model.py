"""Small gradient-boosted harassment model over thread features (docs/10-roadmap.md, Phase 4).

``HarassmentModel`` wraps a scikit-learn ``HistGradientBoostingClassifier`` together with
the feature names it was trained on and a metadata dict (training data, scorer, threshold).
It is saved with joblib under ``models/harassment/`` (git-ignored). ``load_model`` returns
``None`` when the file is missing or unreadable, so callers fall back to the rules.

Only load model files you produced yourself: joblib files are pickles and can run code.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hhd.aggregate.features import FEATURE_NAMES, feature_vector

log = logging.getLogger(__name__)

# The model is small (thousands of threads, ~30 features). OpenMP worker pools cost far more than
# they save at this size and, on a busy CPU, spin-waiting threads slowed training 100-fold in
# testing, so fitting and scoring run single-threaded unless HHD_GBM_THREADS says otherwise.
def _threads() -> int:
    try:
        return max(1, int(os.environ.get("HHD_GBM_THREADS", "1")))
    except ValueError:
        return 1


def _limited():
    from threadpoolctl import threadpool_limits

    return threadpool_limits(limits=_threads(), user_api="openmp")


DEFAULT_PARAMS: dict[str, Any] = {
    "max_iter": 200,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
}


@dataclass
class HarassmentModel:
    estimator: Any
    feature_names: tuple[str, ...] = FEATURE_NAMES
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def threshold(self) -> float:
        return float(self.meta.get("threshold", 0.5))

    def predict_proba(self, X: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=float)
        with _limited():
            return self.estimator.predict_proba(arr)[:, 1]

    def score_features(self, feats: Mapping[str, float]) -> float:
        return float(self.predict_proba([feature_vector(dict(feats), self.feature_names)])[0])

    def save(self, path: str | Path) -> Path:
        import joblib

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"estimator": self.estimator, "feature_names": list(self.feature_names), "meta": self.meta}, out
        )
        return out


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str] = FEATURE_NAMES,
    sample_weight: np.ndarray | None = None,
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> HarassmentModel:
    from sklearn.ensemble import HistGradientBoostingClassifier

    est = HistGradientBoostingClassifier(random_state=seed, **{**DEFAULT_PARAMS, **dict(params or {})})
    arr = np.array(X, dtype=float)
    # A feature that is missing everywhere (e.g. no flagged posts at all) breaks the binner; a
    # constant column is ignored by the trees, so training sees zeros there instead.
    if arr.size:
        arr[:, np.isnan(arr).all(axis=0)] = 0.0
    with _limited():
        est.fit(arr, np.asarray(y, dtype=int), sample_weight=sample_weight)
    return HarassmentModel(estimator=est, feature_names=tuple(feature_names), meta=dict(meta or {}))


def load_model(path: str | Path | None) -> HarassmentModel | None:
    """The saved model, or ``None`` (missing file, bad file, or feature set mismatch)."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        import joblib

        blob = joblib.load(p)
        names = tuple(blob["feature_names"])
        if set(names) - set(FEATURE_NAMES):
            log.warning("harassment model %s uses unknown features; ignoring it", p)
            return None
        return HarassmentModel(estimator=blob["estimator"], feature_names=names, meta=dict(blob.get("meta", {})))
    except Exception as exc:  # noqa: BLE001 - a bad model file must not break the aggregator
        log.warning("could not load harassment model %s: %s", p, exc)
        return None


__all__ = ["DEFAULT_PARAMS", "HarassmentModel", "load_model", "train_model"]
