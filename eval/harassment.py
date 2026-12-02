"""Gate 5 harassment evaluation: rules versus the gradient-boosted model, at realistic prevalence.

Two thread-level tasks share one feature pipeline (``hhd.aggregate.features``):

* **CGA-CMV forecasting.** As in the Conversations Gone Awry literature, each conversation is
  cut before its final comment (in a derailed conversation that comment is the one moderators
  removed) and the systems predict, from the prefix alone, whether the conversation derails.
  The corpus's own train / val / test split is used: the model is fitted on train, decision
  thresholds are chosen on val, and test is scored once.
* **Own corpus.** Reply threads in the own-corpus parquet format (``eval.own_corpus``); the
  thread label is the annotators' session label, and the model is scored out of fold with
  grouped cross-validation because the corpus is small.

Three systems are compared on every task:

* ``per_post``: the maximum fast-tier risk over the thread (the per-post-only baseline);
* ``rules``: the ``pile_on`` / ``repeat_targeting`` rules, replayed through
  ``HarassmentAggregator`` over the flagged posts; the score is the larger of
  (distinct flagged authors / N) and (distinct days / D), and the prediction is "an alert fired";
* ``gbm``: ``HistGradientBoostingClassifier`` over the thread features.

CGA-CMV is balanced by construction (each derailed conversation is paired with a calm one),
so metrics are reported as published (prevalence 0.5) and reweighted to an assumed realistic
prevalence: negatives get weight ``pi_obs (1 - pi) / (pi (1 - pi_obs))`` so the weighted
positive share equals ``pi``. Positive-class F1 and PR-AUC (average precision) carry stratified
bootstrap intervals that keep the class counts fixed.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from hhd.aggregate.aggregator import HarassmentAggregator
from hhd.aggregate.features import (
    FEATURE_NAMES,
    ThreadEvent,
    feature_vector,
    targets,
    thread_features,
    to_epoch,
)
from hhd.aggregate.model import HarassmentModel, train_model
from hhd.config import REPO_ROOT, Settings
from hhd.schemas import Scorer

log = logging.getLogger(__name__)

# Assumed thread-level prevalence of derailment / harassment in live reply threads. CGA-CMV is
# 50% positive by construction. 5% sits between Davidson's ~5% hate and Civil Comments' 8% toxic
# at post level and well above the 0.5% of the DM study, because a thread has many posts.
# 1% is reported as a sensitivity check. Replace with the Phase 3 stratum-A estimate when it exists.
REALISTIC_PREVALENCE = 0.05
LOW_PREVALENCE = 0.01
DEFAULT_PREVALENCES: tuple[float | None, ...] = (None, REALISTIC_PREVALENCE, LOW_PREVALENCE)

SCORE_CACHE_DIR = REPO_ROOT / "data" / "interim" / "harassment_scores"
MODEL_DIR = REPO_ROOT / "models" / "harassment"
SYSTEMS: tuple[str, ...] = ("per_post", "rules", "gbm")
SCORE_COLUMNS: tuple[str, ...] = ("p_hate", "toxic", "harass_max", "risk")


# ---------------------------------------------------------------------------
# Weighted metrics with stratified bootstrap intervals
# ---------------------------------------------------------------------------


def prevalence_weights(y: Sequence[int] | np.ndarray, target: float | None) -> np.ndarray:
    """Sample weights that move the positive share of ``y`` to ``target`` (``None``: all ones)."""
    t = np.asarray(y, dtype=int)
    w = np.ones(t.size, dtype=float)
    if target is None or t.size == 0:
        return w
    pi = t.mean()
    if pi <= 0 or pi >= 1:
        return w
    if not 0 < target < 1:
        raise ValueError(f"target prevalence must be in (0, 1), got {target}")
    w[t == 0] = pi * (1 - target) / (target * (1 - pi))
    return w


def weighted_f1(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> float:
    if len(y) == 0:
        return float("nan")
    return float(f1_score(y, pred, sample_weight=w, zero_division=0))


def weighted_pr_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    if len(y) == 0 or np.asarray(y).sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s, sample_weight=w))


def stratified_bootstrap_ci(
    fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile interval; positives and negatives are resampled separately so the
    (weighted) prevalence stays at its target in every replicate."""
    y = np.asarray(y, dtype=int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if pos.size == 0 or neg.size == 0 or n <= 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        v = fn(y[idx], np.asarray(x)[idx], np.asarray(w)[idx])
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def best_threshold(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None, max_candidates: int = 200) -> float:
    """Threshold on ``s`` that maximises (weighted) positive-class F1; chosen on a dev split."""
    s = np.asarray(s, dtype=float)
    finite = s[np.isfinite(s)]
    if finite.size == 0:
        return 0.5
    cands = np.unique(np.quantile(finite, np.linspace(0, 1, max_candidates)))
    best_t, best_f = float(cands[-1]), -1.0
    for t in cands:
        f = weighted_f1(y, (s >= t).astype(int), w)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


# ---------------------------------------------------------------------------
# Scoring utterances (with an on-disk cache keyed by model version)
# ---------------------------------------------------------------------------


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "scorer"


def score_posts(
    scorer: Scorer,
    df: pd.DataFrame,
    *,
    id_col: str = "post_id",
    text_col: str = "text",
    cache_dir: str | Path | None = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Copy of ``df`` with ``p_hate, toxic, harass_max, risk`` from ``scorer``.

    With ``cache_dir`` set, scores are read from and appended to
    ``<cache_dir>/<model_version>.parquet`` keyed by ``id_col``, so a long CPU run is never repeated.
    """
    from eval.gates import score_frame

    out = df.reset_index(drop=True).copy()
    cache_path = Path(cache_dir) / f"{_safe(str(getattr(scorer, 'model_version', 'scorer')))}.parquet" if cache_dir else None
    cached = pd.read_parquet(cache_path) if cache_path and cache_path.exists() else pd.DataFrame(columns=["id", *SCORE_COLUMNS])
    cached = cached.drop_duplicates("id", keep="last").set_index("id")
    ids = out[id_col].astype(str)
    todo = out[~ids.isin(cached.index)]
    if len(todo):
        scored = score_frame(scorer, todo[[id_col, text_col]].rename(columns={text_col: "text"}), batch_size=batch_size)
        new = scored[[id_col, *SCORE_COLUMNS]].rename(columns={id_col: "id"}).assign(id=lambda d: d["id"].astype(str))
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            merged = new if cached.empty else pd.concat([cached.reset_index(), new], ignore_index=True)
            merged.to_parquet(cache_path, index=False)
        cached = new.set_index("id") if cached.empty else pd.concat([cached, new.set_index("id")])
        cached = cached[~cached.index.duplicated(keep="last")]
    for col in SCORE_COLUMNS:
        out[col] = ids.map(cached[col]).astype(float).to_numpy()
    return out


# ---------------------------------------------------------------------------
# Thread frames: features, rules, labels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThreadColumns:
    thread: str = "thread_id"
    post: str = "post_id"
    author: str = "author_id"
    parent: str = "parent_id"
    ts: str = "ts"
    text: str = "text"
    target: str | None = None


CGA_COLUMNS = ThreadColumns(
    thread="conversation_id", post="utterance_id", author="speaker", parent="reply_to", ts="timestamp"
)
OWN_COLUMNS = ThreadColumns(ts="created_at", target="target_id")


def _events(g: pd.DataFrame, cols: ThreadColumns, flagged_only: bool, flag_threshold: float) -> list[ThreadEvent]:
    evs: list[ThreadEvent] = []
    has = {c: c in g.columns for c in (*SCORE_COLUMNS, cols.text)}
    for r in g.to_dict("records"):
        risk = float(r["risk"]) if has["risk"] else math.nan
        if flagged_only and not (risk >= flag_threshold):
            continue
        parent = r.get(cols.parent)
        target = r.get(cols.target) if cols.target else None
        evs.append(
            ThreadEvent(
                post_id=str(r[cols.post]),
                author_id=str(r[cols.author]),
                ts=to_epoch(r[cols.ts]),
                parent_id=None if parent is None or (isinstance(parent, float) and math.isnan(parent)) else str(parent),
                risk=math.nan if flagged_only else risk,
                toxic=math.nan if flagged_only or not has["toxic"] else float(r["toxic"]),
                harass=math.nan if flagged_only or not has["harass_max"] else float(r["harass_max"]),
                hate=math.nan if flagged_only or not has["p_hate"] else float(r["p_hate"]),
                text_len=float(len(str(r[cols.text]))) if has[cols.text] and not flagged_only else math.nan,
                target_id=None if target is None or (isinstance(target, float) and math.isnan(target)) else str(target),
            )
        )
    return evs


def rule_score(events: Sequence[ThreadEvent], settings: Settings) -> tuple[float, int]:
    """Replay flagged events through ``HarassmentAggregator`` and return ``(score, alert)``.

    ``events`` are the flagged posts only. The score is the largest ratio of a signal count to
    its alert threshold seen at any event time; ``alert`` is 1 when any signal reached alert level.
    """
    agg = HarassmentAggregator(settings.model_copy(update={"harassment_model_enabled": False}))
    tg = targets(events)
    best, alert = 0.0, 0
    ordered = sorted(zip(events, tg, strict=True), key=lambda et: (to_epoch(et[0].ts), et[0].post_id))
    for ev, target in ordered:
        if target is None or target == ev.author_id:
            continue
        ts = datetime.fromtimestamp(to_epoch(ev.ts), UTC)
        agg.add_event(ev.author_id, target, ev.post_id, ts)
        for sig in agg.evaluate(target, ts):
            denom = settings.pile_on_min_authors if sig.signal == "pile_on" else settings.repeat_min_days
            best = max(best, sig.count / max(denom, 1))
            alert = max(alert, int(sig.level == "alert"))
    return best, alert


def thread_frame(
    posts: pd.DataFrame,
    cols: ThreadColumns,
    settings: Settings,
    *,
    flag_threshold: float = 0.5,
    carry: Sequence[str] = (),
) -> pd.DataFrame:
    """One row per thread: ``thread_id``, carried columns, ``FEATURE_NAMES``, ``rules_score``,
    ``rules_alert``, ``per_post`` (max risk) and ``flagged_view_*`` features (flagged posts only,
    scores hidden: what the runtime aggregator sees)."""
    rows: list[dict[str, Any]] = []
    window = settings.pile_on_window_hours * 3600.0
    repeat = settings.repeat_window_days * 86400.0
    for tid, g in posts.groupby(cols.thread, sort=True):
        full = _events(g, cols, flagged_only=False, flag_threshold=flag_threshold)
        flagged = _events(g, cols, flagged_only=True, flag_threshold=flag_threshold)
        feats = thread_features(full, flag_threshold=flag_threshold, pile_on_window_s=window, repeat_window_s=repeat)
        fview = thread_features(flagged, flag_threshold=flag_threshold, pile_on_window_s=window, repeat_window_s=repeat)
        # Rules see the flagged posts with their structure (targets resolved against the full thread).
        flagged_ids = {e.post_id for e in flagged}
        tgt = targets(full)
        rule_events = [
            ThreadEvent(post_id=e.post_id, author_id=e.author_id, ts=e.ts, target_id=t)
            for e, t in zip(full, tgt, strict=True)
            if e.post_id in flagged_ids
        ]
        rscore, ralert = rule_score(rule_events, settings)
        row: dict[str, Any] = {"thread_id": tid}
        for c in carry:
            row[c] = g[c].iloc[0]
        row.update(feats)
        row.update({f"flagged_view_{k}": v for k, v in fview.items()})
        row["rules_score"] = rscore
        row["rules_alert"] = ralert
        row["per_post"] = feats["risk_max"]
        rows.append(row)
    return pd.DataFrame(rows)


def cga_threads(
    utts: pd.DataFrame, settings: Settings, *, flag_threshold: float = 0.5
) -> pd.DataFrame:
    """Thread frame for the CGA forecasting task: every conversation minus its final comment."""
    prefix = utts[~utts["is_last"].astype(bool)]
    return thread_frame(prefix, CGA_COLUMNS, settings, flag_threshold=flag_threshold, carry=("label", "split"))


def X_of(frame: pd.DataFrame, prefix: str = "") -> np.ndarray:
    return frame[[f"{prefix}{k}" for k in FEATURE_NAMES]].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Evaluation tables
# ---------------------------------------------------------------------------


@dataclass
class SystemScores:
    """Scores and binary predictions of one system on one evaluation set."""

    name: str
    score: np.ndarray
    pred: dict[float | None, np.ndarray] = field(default_factory=dict)  # per prevalence
    threshold: dict[float | None, float | None] = field(default_factory=dict)


def evaluate_table(
    y: np.ndarray,
    systems: Sequence[SystemScores],
    prevalences: Sequence[float | None],
    *,
    dataset: str,
    n_bootstrap: int = 1000,
    seed: int = 0,
    base_weights: np.ndarray | None = None,
) -> pd.DataFrame:
    """Rows ``dataset, prevalence, system, positive_f1, f1_lo, f1_hi, pr_auc, pr_lo, pr_hi, threshold, n, n_pos``."""
    y = np.asarray(y, dtype=int)
    rows: list[dict[str, Any]] = []
    for prev in prevalences:
        w = prevalence_weights(y, prev)
        if base_weights is not None:
            w = w * np.asarray(base_weights, dtype=float)
        for sys in systems:
            pred = sys.pred.get(prev)
            if pred is None:
                pred = sys.pred.get(None, (sys.score >= 0.5).astype(int))
            f1 = weighted_f1(y, pred, w)
            pr = weighted_pr_auc(y, sys.score, w)
            f1_ci = stratified_bootstrap_ci(weighted_f1, y, pred, w, n=n_bootstrap, seed=seed)
            pr_ci = stratified_bootstrap_ci(weighted_pr_auc, y, sys.score, w, n=n_bootstrap, seed=seed)
            rows.append(
                {
                    "dataset": dataset,
                    "prevalence": "as sampled" if prev is None else f"{prev:g}",
                    "system": sys.name,
                    "positive_f1": f1,
                    "f1_lo": f1_ci[0],
                    "f1_hi": f1_ci[1],
                    "pr_auc": pr,
                    "pr_lo": pr_ci[0],
                    "pr_hi": pr_ci[1],
                    "threshold": float("nan") if sys.threshold.get(prev) is None else float(sys.threshold[prev]),
                    "n": int(y.size),
                    "n_pos": int(y.sum()),
                }
            )
    return pd.DataFrame(rows)


def _tuned(name: str, s_val: np.ndarray, y_val: np.ndarray, s_test: np.ndarray, prevalences: Sequence[float | None]) -> SystemScores:
    sys = SystemScores(name=name, score=s_test)
    for prev in prevalences:
        t = best_threshold(y_val, s_val, prevalence_weights(y_val, prev))
        sys.threshold[prev] = t
        sys.pred[prev] = (s_test >= t).astype(int)
    return sys


def _rules(frame: pd.DataFrame) -> SystemScores:
    alert = frame["rules_alert"].to_numpy(dtype=int)
    return SystemScores(name="rules", score=frame["rules_score"].to_numpy(dtype=float), pred={None: alert})


@dataclass
class CGAResult:
    table: pd.DataFrame
    model: HarassmentModel
    runtime_model: HarassmentModel
    n_conversations: dict[str, int]
    feature_importance: pd.DataFrame | None = None


def run_cga(
    scorer: Scorer,
    settings: Settings,
    *,
    utts: pd.DataFrame | None = None,
    max_conversations: int | None = None,
    prevalences: Sequence[float | None] = DEFAULT_PREVALENCES,
    flag_threshold: float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = 0,
    cache_dir: str | Path | None = SCORE_CACHE_DIR,
) -> CGAResult:
    """Fit on train, tune thresholds on val, score test; returns the table and both fitted models."""
    from eval import datasets

    if utts is None:
        utts = datasets.load_cga_cmv(max_rows=max_conversations, seed=seed)
    prefix = utts[~utts["is_last"].astype(bool)]
    scored = score_posts(scorer, prefix, id_col="utterance_id", cache_dir=cache_dir)
    scored["is_last"] = False
    threads = cga_threads(scored, settings, flag_threshold=flag_threshold)
    parts = {s: threads[threads["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if min(len(p) for p in parts.values()) == 0 or parts["train"]["label"].nunique() < 2:
        raise ValueError("CGA-CMV needs train, val and test conversations of both classes")
    tr, va, te = parts["train"], parts["val"], parts["test"]
    meta = {
        "dataset": "cga_cmv",
        "scorer": str(getattr(scorer, "model_version", "unknown")),
        "flag_threshold": flag_threshold,
        "n_train": len(tr),
        "seed": seed,
    }
    model = train_model(X_of(tr), tr["label"].to_numpy(), seed=seed, meta={**meta, "view": "thread"})
    runtime = train_model(
        X_of(tr, "flagged_view_"), tr["label"].to_numpy(), seed=seed, meta={**meta, "view": "flagged_events"}
    )
    y_va, y_te = va["label"].to_numpy(dtype=int), te["label"].to_numpy(dtype=int)
    s_va, s_te = model.predict_proba(X_of(va)), model.predict_proba(X_of(te))
    r_va, r_te = runtime.predict_proba(X_of(va, "flagged_view_")), runtime.predict_proba(X_of(te, "flagged_view_"))
    pp_va = va["per_post"].fillna(0.0).to_numpy(dtype=float)
    pp_te = te["per_post"].fillna(0.0).to_numpy(dtype=float)
    systems = [
        _tuned("per_post", pp_va, y_va, pp_te, prevalences),
        _rules(te),
        _tuned("gbm", s_va, y_va, s_te, prevalences),
        _tuned("gbm_flagged_view", r_va, y_va, r_te, prevalences),
    ]
    realistic = next((p for p in prevalences if p is not None), None)
    model.meta["threshold"] = systems[2].threshold.get(realistic, 0.5)
    model.meta["realistic_prevalence"] = realistic
    runtime.meta["threshold"] = systems[3].threshold.get(realistic, 0.5)
    runtime.meta["realistic_prevalence"] = realistic
    table = evaluate_table(y_te, systems, prevalences, dataset="cga_cmv", n_bootstrap=n_bootstrap, seed=seed)
    return CGAResult(
        table=table,
        model=model,
        runtime_model=runtime,
        n_conversations={k: len(v) for k, v in parts.items()},
        feature_importance=permutation_importance(model, X_of(te), y_te, seed=seed),
    )


def permutation_importance(model: HarassmentModel, X: np.ndarray, y: np.ndarray, seed: int = 0, top: int = 10) -> pd.DataFrame:
    """Drop in average precision when each feature is shuffled (test split), top ``top`` features."""
    from sklearn.inspection import permutation_importance as _pi

    if len(np.unique(y)) < 2:
        return pd.DataFrame(columns=["feature", "importance"])
    from hhd.aggregate.model import _limited

    with _limited():
        res = _pi(model.estimator, X, y, scoring="average_precision", n_repeats=5, random_state=seed)
    df = pd.DataFrame({"feature": list(model.feature_names), "importance": res.importances_mean})
    return df.sort_values("importance", ascending=False).head(top).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Own corpus (thread level, grouped cross-validation)
# ---------------------------------------------------------------------------


def own_thread_labels(posts: pd.DataFrame) -> pd.Series:
    """Session label per thread: ``thread_label`` when annotated, else 'any reply labelled positive'."""
    if "thread_label" in posts.columns:
        return posts.groupby("thread_id")["thread_label"].max().astype(int)
    return posts.groupby("thread_id")["label"].max().astype(int)


def run_own_corpus(
    scorer: Scorer,
    settings: Settings,
    posts: pd.DataFrame,
    *,
    prevalences: Sequence[float | None] = (None,),
    flag_threshold: float = 0.5,
    n_folds: int = 5,
    n_bootstrap: int = 1000,
    seed: int = 0,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Thread-level table on the own-corpus format. Out-of-fold GBM scores from grouped CV;
    thresholds for ``per_post`` and ``gbm`` are chosen inside each training fold. When the corpus
    has a ``sample_weight`` column (inverse inclusion probability per stratum) a second block of
    rows reweights to the estimated base rate."""
    from sklearn.model_selection import StratifiedKFold

    scored = score_posts(scorer, posts, id_col="post_id", cache_dir=cache_dir)
    threads = thread_frame(scored, OWN_COLUMNS, settings, flag_threshold=flag_threshold)
    labels = own_thread_labels(posts)
    threads["label"] = threads["thread_id"].map(labels).astype(int)
    y = threads["label"].to_numpy(dtype=int)
    X = X_of(threads)
    pp = threads["per_post"].fillna(0.0).to_numpy(dtype=float)
    oof = np.zeros(len(threads))
    gbm_pred = {p: np.zeros(len(threads), dtype=int) for p in prevalences}
    pp_pred = {p: np.zeros(len(threads), dtype=int) for p in prevalences}
    k = int(min(n_folds, max(2, min(np.bincount(y, minlength=2)))))
    folds = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr_idx, te_idx in folds.split(X, y):
        m = train_model(X[tr_idx], y[tr_idx], seed=seed)
        s_tr = m.predict_proba(X[tr_idx])
        oof[te_idx] = m.predict_proba(X[te_idx])
        for p in prevalences:
            w = prevalence_weights(y[tr_idx], p)
            gbm_pred[p][te_idx] = (oof[te_idx] >= best_threshold(y[tr_idx], s_tr, w)).astype(int)
            pp_pred[p][te_idx] = (pp[te_idx] >= best_threshold(y[tr_idx], pp[tr_idx], w)).astype(int)
    systems = [
        SystemScores("per_post", pp, pred=pp_pred),
        _rules(threads),
        SystemScores("gbm", oof, pred=gbm_pred),
    ]
    table = evaluate_table(y, systems, prevalences, dataset="own_corpus", n_bootstrap=n_bootstrap, seed=seed)
    if "sample_weight" in posts.columns:
        sw = posts.groupby("thread_id")["sample_weight"].first()
        weights = threads["thread_id"].map(sw).astype(float).to_numpy()
        rw = evaluate_table(
            y, systems, [None], dataset="own_corpus_reweighted", n_bootstrap=n_bootstrap, seed=seed, base_weights=weights
        )
        rw["prevalence"] = f"stratum-weighted ({float(np.average(y, weights=weights)):.3f})"
        table = pd.concat([table, rw], ignore_index=True)
    return table


# ---------------------------------------------------------------------------
# Reading the table
# ---------------------------------------------------------------------------


def lookup(table: pd.DataFrame, dataset: str, prevalence: str, system: str) -> Mapping[str, Any] | None:
    hit = table[(table["dataset"] == dataset) & (table["prevalence"] == prevalence) & (table["system"] == system)]
    return None if hit.empty else hit.iloc[0].to_dict()


def beats_per_post(table: pd.DataFrame, dataset: str, prevalence: str, system: str = "gbm") -> bool | None:
    """Gate 5 pass rule: ``system`` PR-AUC interval lies entirely above the per-post interval."""
    a, b = lookup(table, dataset, prevalence, system), lookup(table, dataset, prevalence, "per_post")
    if a is None or b is None or any(math.isnan(float(v)) for v in (a["pr_lo"], b["pr_hi"])):
        return None
    return bool(a["pr_lo"] > b["pr_hi"])


__all__ = [
    "CGA_COLUMNS",
    "DEFAULT_PREVALENCES",
    "LOW_PREVALENCE",
    "MODEL_DIR",
    "OWN_COLUMNS",
    "REALISTIC_PREVALENCE",
    "SCORE_CACHE_DIR",
    "CGAResult",
    "SystemScores",
    "ThreadColumns",
    "beats_per_post",
    "best_threshold",
    "cga_threads",
    "evaluate_table",
    "feature_vector",
    "lookup",
    "own_thread_labels",
    "prevalence_weights",
    "rule_score",
    "run_cga",
    "run_own_corpus",
    "score_posts",
    "stratified_bootstrap_ci",
    "thread_frame",
    "weighted_f1",
    "weighted_pr_auc",
]
