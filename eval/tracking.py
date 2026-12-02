"""MLflow logging for evaluation runs (docs/10-roadmap.md: "MLflow runs for every baseline").

Runs go to ``mlruns/mlflow.db`` (SQLite, git-ignored) with artifacts in
``mlruns/artifacts`` unless ``MLFLOW_TRACKING_URI`` is set. Browse them with
``mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db``. Logging never fails an
evaluation: if MLflow is missing or errors, a warning is printed and the run continues.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from hhd.config import REPO_ROOT

log = logging.getLogger(__name__)

DEFAULT_EXPERIMENT = "hhd-eval"


MLRUNS_DIR = REPO_ROOT / "mlruns"


def _tracking_uri() -> str:
    """SQLite store under mlruns/ (MLflow 3 refuses new runs in the old file store)."""
    if uri := os.environ.get("MLFLOW_TRACKING_URI"):
        return uri
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').resolve().as_posix()}"


def _ensure_experiment(mlflow: Any, name: str) -> None:
    if mlflow.get_experiment_by_name(name) is None:
        artifacts = (MLRUNS_DIR / "artifacts").resolve()
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(name)


def flatten_metrics(results: Iterable[Any]) -> dict[str, float]:
    """``GateResult`` list -> ``{"g1_hatexplain_macro_f1": 0.61, ...}`` with finite floats only."""
    out: dict[str, float] = {}
    for r in results:
        for key, val in (r.metrics or {}).items():
            if isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(float(val)):
                out[f"g{r.gate}_{key}"] = float(val)
        if r.passed is not None:
            out[f"g{r.gate}_passed"] = 1.0 if r.passed else 0.0
    return out


def log_run(
    run_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    artifacts: Iterable[Path] = (),
    experiment: str = DEFAULT_EXPERIMENT,
    tags: Mapping[str, str] | None = None,
) -> str | None:
    """Log one run; returns the run id, or ``None`` if MLflow is unavailable."""
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; skipping experiment logging")
        return None
    try:
        mlflow.set_tracking_uri(_tracking_uri())
        _ensure_experiment(mlflow, experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: ("" if v is None else str(v))[:500] for k, v in params.items()})
            clean = {k: float(v) for k, v in metrics.items() if v is not None and math.isfinite(float(v))}
            if clean:
                mlflow.log_metrics(clean)
            if tags:
                mlflow.set_tags(dict(tags))
            for path in artifacts:
                if Path(path).exists():
                    mlflow.log_artifact(str(path))
            return str(run.info.run_id)
    except Exception as exc:  # noqa: BLE001 - tracking must never break an evaluation
        log.warning("mlflow logging failed: %s", exc)
        return None


__all__ = ["log_run", "flatten_metrics", "DEFAULT_EXPERIMENT"]
