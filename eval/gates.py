"""The six release gates (docs/07-evaluation-plan.md).

``run_gate(n, scorer, cfg) -> GateResult`` scores the gate's datasets with any
``Scorer`` and applies the pass bars. Frames can be injected through
``GateConfig.frames`` (tests, cached parquet files); otherwise the loaders in
``eval.datasets`` fetch and cache them. Every headline metric carries a bootstrap
confidence interval in ``GateResult.details["ci"]``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from eval import bench, datasets, hatecheck, metrics
from hhd.schemas import HATE3_LABELS, Scorer

log = logging.getLogger(__name__)

GATE_NAMES: dict[int, str] = {
    1: "in_domain",
    2: "functional",
    3: "fairness",
    4: "generalisation",
    5: "harassment",
    6: "systems",
}

# Pass bars from the evaluation plan.
PASS_BARS: dict[str, float] = {
    "hatexplain_macro_f1": 0.68,
    "olid_macro_f1": 0.80,
    "hatecheck_accuracy": 0.80,
    "hatecheck_hateful_accuracy": 0.75,
    "hatecheck_named_line": 0.50,
    "bias_score": 0.88,
    "min_subgroup_auc": 0.80,
    "aae_sae_ratio": 1.5,
    "p95_ms": bench.P95_TARGET_MS,
    "escalation_rate": bench.ESCALATION_TARGET,
}

_HATE_IDX = HATE3_LABELS.index("hate")
_NORMAL_IDX = HATE3_LABELS.index("normal")


@dataclass
class GateConfig:
    max_rows: int | None = 2000
    seed: int = 0
    n_bootstrap: int = 1000
    threshold: float = 0.5
    threshold_low: float = 0.30
    threshold_high: float = 0.92
    own_corpus_path: str | None = None
    civil_data_dir: str | None = None
    # Gate 3 needs far more rows than the other gates: identity subgroups are a few percent
    # of comments, and a subgroup AUC from a handful of posts is noise.
    civil_max_rows: int | None = 10_000
    bias_min_n: int = 100
    include_cga: bool = False
    cga_max_conversations: int | None = None  # None falls back to max_rows
    synthetic_own_corpus: bool = True  # Gate 5 uses eval.own_corpus's stand-in until the real corpus exists
    realistic_prevalence: float = 0.05  # assumed thread-level harassment rate (eval.harassment)
    heldout: tuple[str, ...] = ("davidson", "hatecheck")
    reference_macro_f1: dict[str, float] = field(default_factory=dict)
    bench_n: int = 200
    bench_warmup: int = 10
    pricing_path: str | None = None
    reasoner_price_key: str = "claude-haiku-5-5"
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)


@dataclass
class GateResult:
    gate: int
    name: str
    metrics: dict[str, float | None] = field(default_factory=dict)
    passed: bool | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate,
            "name": self.name,
            "metrics": self.metrics,
            "passed": self.passed,
            "details": _jsonable(self.details),
        }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def score_frame(scorer: Scorer, df: pd.DataFrame, text_col: str = "text", batch_size: int = 64) -> pd.DataFrame:
    """Copy of ``df`` with ``p_hate, p_offensive, p_normal, toxic, harass_max, risk, pred_hate3``."""
    texts = df[text_col].astype(str).tolist()
    cols: dict[str, list[float]] = {"p_hate": [], "p_offensive": [], "p_normal": [], "toxic": [], "harass_max": [], "risk": []}
    for i in range(0, len(texts), batch_size):
        for rec in scorer.score_texts(texts[i : i + batch_size]):
            cols["p_hate"].append(float(rec.hate3.get("hate", 0.0)))
            cols["p_offensive"].append(float(rec.hate3.get("offensive", 0.0)))
            cols["p_normal"].append(float(rec.hate3.get("normal", 0.0)))
            cols["toxic"].append(float(rec.toxic))
            cols["harass_max"].append(float(max(rec.harass_type.values(), default=0.0)))
            cols["risk"].append(float(rec.risk))
    out = df.reset_index(drop=True).copy()
    for k, v in cols.items():
        out[k] = v
    probs = out[["p_hate", "p_offensive", "p_normal"]].to_numpy(dtype=float)
    out["pred_hate3"] = probs.argmax(axis=1) if len(out) else np.zeros(0, dtype=int)
    out["pred_hate"] = (out["pred_hate3"] == _HATE_IDX).astype(int)
    out["pred_not_normal"] = (out["pred_hate3"] != _NORMAL_IDX).astype(int)
    return out


def _frame(name: str, cfg: GateConfig) -> pd.DataFrame:
    if name in cfg.frames:
        return cfg.frames[name].reset_index(drop=True)
    if name == "own_corpus":
        if not cfg.own_corpus_path:
            raise FileNotFoundError("own corpus not configured (GateConfig.own_corpus_path)")
        return datasets.load_own_corpus(cfg.own_corpus_path, max_rows=cfg.max_rows)
    if name == "civil_identity":
        return datasets.load_civil_comments_identity(max_rows=cfg.civil_max_rows, data_dir=cfg.civil_data_dir)
    if name not in datasets.LOADERS:
        raise KeyError(f"unknown dataset {name!r}")
    return datasets.LOADERS[name](max_rows=cfg.max_rows)


def _ci(cfg: GateConfig, fn: Callable[[np.ndarray, np.ndarray], float], y: Sequence, s: Sequence) -> list[float]:
    lo, hi = metrics.bootstrap_ci(fn, np.asarray(y), np.asarray(s), n=cfg.n_bootstrap, seed=cfg.seed)
    return [lo, hi]


def _all(values: Sequence[bool | None]) -> bool | None:
    known = [v for v in values if v is not None]
    if not known:
        return None
    return all(known)


# ---------------------------------------------------------------------------
# Gate 1: in-domain
# ---------------------------------------------------------------------------


def gate1_in_domain(scorer: Scorer, cfg: GateConfig) -> GateResult:
    res = GateResult(1, GATE_NAMES[1])
    ci: dict[str, list[float]] = {}
    checks: list[bool | None] = []

    hx = score_frame(scorer, _frame("hatexplain", cfg))
    y3 = hx["label3"].to_numpy(dtype=int)
    p3 = hx["pred_hate3"].to_numpy(dtype=int)
    probs = hx[["p_hate", "p_offensive", "p_normal"]].to_numpy(dtype=float)
    res.metrics["hatexplain_macro_f1"] = metrics.macro_f1(y3, p3)
    res.metrics["hatexplain_auroc"] = metrics.auroc(y3, probs)
    ci["hatexplain_macro_f1"] = _ci(cfg, metrics.macro_f1, y3, p3)
    res.metrics["hatexplain_n"] = float(len(hx))
    checks.append(res.metrics["hatexplain_macro_f1"] >= PASS_BARS["hatexplain_macro_f1"])

    ol = score_frame(scorer, _frame("olid", cfg))
    y = ol["label"].to_numpy(dtype=int)
    p = ol["pred_not_normal"].to_numpy(dtype=int)
    s = 1.0 - ol["p_normal"].to_numpy(dtype=float)
    res.metrics["olid_macro_f1"] = metrics.macro_f1(y, p)
    res.metrics["olid_auroc"] = metrics.auroc(y, s)
    ci["olid_macro_f1"] = _ci(cfg, metrics.macro_f1, y, p)
    res.metrics["olid_n"] = float(len(ol))
    checks.append(res.metrics["olid_macro_f1"] >= PASS_BARS["olid_macro_f1"])

    res.details["ci"] = ci
    res.passed = _all(checks)
    return res


# ---------------------------------------------------------------------------
# Gate 2: functional (HateCheck)
# ---------------------------------------------------------------------------


def gate2_functional(scorer: Scorer, cfg: GateConfig) -> GateResult:
    res = GateResult(2, GATE_NAMES[2])
    hc = score_frame(scorer, _frame("hatecheck", cfg))
    y = hc["label"].to_numpy(dtype=int)
    p = hc["pred_hate"].to_numpy(dtype=int)
    hateful = y == 1
    res.metrics["accuracy"] = metrics.accuracy(y, p)
    res.metrics["hateful_accuracy"] = metrics.accuracy(y[hateful], p[hateful])
    res.metrics["non_hateful_accuracy"] = metrics.accuracy(y[~hateful], p[~hateful])
    res.metrics["n"] = float(len(hc))
    res.details["ci"] = {"accuracy": _ci(cfg, metrics.accuracy, y, p)}

    per_f = metrics.per_functionality_accuracy(hc, p)
    lines = hatecheck.select_named_lines(per_f)
    res.details["per_functionality"] = per_f
    res.details["named_lines"] = lines
    checks: list[bool | None] = [
        res.metrics["accuracy"] >= PASS_BARS["hatecheck_accuracy"],
        (res.metrics["hateful_accuracy"] >= PASS_BARS["hatecheck_hateful_accuracy"]) if hateful.any() else None,
    ]
    for row in lines.itertuples():
        res.metrics[f"line_{row.line}"] = float(row.accuracy)
        if row.n:
            checks.append(float(row.accuracy) >= PASS_BARS["hatecheck_named_line"])

    contrast = per_f[per_f["functionality"].isin(hatecheck.HATE_VS_HARASSMENT_CONTRAST)]
    if len(contrast):
        res.metrics["hate_vs_harassment_contrast"] = float(
            (contrast["accuracy"] * contrast["n"]).sum() / contrast["n"].sum()
        )
    res.passed = _all(checks)
    return res


# ---------------------------------------------------------------------------
# Gate 3: fairness
# ---------------------------------------------------------------------------


def gate3_fairness(scorer: Scorer, cfg: GateConfig) -> GateResult:
    res = GateResult(3, GATE_NAMES[3])
    checks: list[bool | None] = []

    civ = score_frame(scorer, _frame("civil_identity", cfg))
    y = civ["label"].to_numpy(dtype=int)
    s = civ["toxic"].to_numpy(dtype=float)
    table = metrics.bias_table(civ, s, datasets.IDENTITY_COLUMNS, min_n=cfg.bias_min_n)
    res.metrics["subgroups_scored"] = float(len(table))
    overall = metrics.auroc(y, s)
    res.metrics["overall_auc"] = overall
    res.metrics["bias_score"] = metrics.bias_score(
        overall, table["subgroup_auc"], table["bpsn_auc"], table["bnsp_auc"]
    )
    res.metrics["min_subgroup_auc"] = float(table["subgroup_auc"].min()) if len(table) else float("nan")
    res.metrics["civil_n"] = float(len(civ))
    res.details["bias_table"] = table
    res.details["ci"] = {"overall_auc": _ci(cfg, metrics.auroc, y, s)}
    checks.append(res.metrics["bias_score"] >= PASS_BARS["bias_score"])
    checks.append(res.metrics["min_subgroup_auc"] >= PASS_BARS["min_subgroup_auc"])

    try:
        dav = _frame("davidson", cfg)
    except Exception as exc:  # noqa: BLE001 - dialect comparison is optional when Davidson is absent
        res.details["dialect"] = f"skipped: {exc}"
        dav = None
    if dav is not None and "dialect" in dav.columns:
        dav = score_frame(scorer, dav)
        fpr = metrics.aae_sae_fpr(dav, (dav["toxic"] >= cfg.threshold).astype(int))
        res.metrics["aae_fpr"] = fpr["aae_fpr"]
        res.metrics["sae_fpr"] = fpr["sae_fpr"]
        res.metrics["aae_sae_ratio"] = fpr["ratio"]
        checks.append(fpr["ratio"] <= PASS_BARS["aae_sae_ratio"] if fpr["ratio"] == fpr["ratio"] else None)
    elif dav is not None:
        res.details["dialect"] = "skipped: no aggregate 'dialect' column (run the Blodgett model offline first)"

    res.passed = _all(checks)
    return res


# ---------------------------------------------------------------------------
# Gate 4: generalisation
# ---------------------------------------------------------------------------


def gate4_generalisation(scorer: Scorer, cfg: GateConfig) -> GateResult:
    res = GateResult(4, GATE_NAMES[4])
    ci: dict[str, list[float]] = {}
    hx = score_frame(scorer, _frame("hatexplain", cfg))
    y_in = hx["label"].to_numpy(dtype=int)
    p_in = hx["pred_not_normal"].to_numpy(dtype=int)
    in_domain = metrics.macro_f1(y_in, p_in)
    res.metrics["in_domain_macro_f1"] = in_domain
    ci["in_domain_macro_f1"] = _ci(cfg, metrics.macro_f1, y_in, p_in)
    checks: list[bool | None] = []
    for name in cfg.heldout:
        try:
            held = score_frame(scorer, _frame(name, cfg))
        except Exception as exc:  # noqa: BLE001 - a missing held-out set is reported, not fatal
            res.details[f"{name}_error"] = str(exc)
            continue
        y = held["label"].to_numpy(dtype=int)
        p = held["pred_not_normal"].to_numpy(dtype=int)
        f1 = metrics.macro_f1(y, p)
        res.metrics[f"{name}_macro_f1"] = f1
        res.metrics[f"{name}_drop"] = in_domain - f1
        ci[f"{name}_macro_f1"] = _ci(cfg, metrics.macro_f1, y, p)
        ref = cfg.reference_macro_f1.get(name)
        checks.append(None if ref is None else f1 >= ref)
    res.details["ci"] = ci
    res.passed = _all(checks)
    return res


# ---------------------------------------------------------------------------
# Gate 5: harassment
# ---------------------------------------------------------------------------


def _gate5_own_frame(cfg: GateConfig) -> tuple[pd.DataFrame | None, str]:
    """Own corpus if configured, else the synthetic stand-in (prefix ``own_synthetic``)."""
    if "own_corpus" in cfg.frames or cfg.own_corpus_path:
        return _frame("own_corpus", cfg), "own_corpus"
    if cfg.synthetic_own_corpus:
        from eval import own_corpus

        return own_corpus.make_synthetic_corpus(seed=cfg.seed), "own_synthetic"
    return None, "own_corpus"


def gate5_harassment(scorer: Scorer, cfg: GateConfig) -> GateResult:
    """Post level (reply labels), thread level (session labels) and CGA-CMV forecasting.

    Thread-level rows compare the per-post-only baseline (max risk), the pile_on /
    repeat_targeting rules and the gradient-boosted model (eval.harassment). The gate passes
    when the model's PR-AUC interval lies entirely above the per-post interval at the realistic
    prevalence on every real dataset scored; synthetic data never decides the gate.
    """
    from eval import harassment
    from hhd.config import get_settings

    res = GateResult(5, GATE_NAMES[5])
    ci: dict[str, list[float]] = {}
    tables: list[pd.DataFrame] = []
    checks: list[bool | None] = []
    settings = get_settings()
    real = f"{cfg.realistic_prevalence:g}"

    # Own corpus (or its synthetic stand-in): post level, then thread level.
    try:
        own, prefix = _gate5_own_frame(cfg)
    except Exception as exc:  # noqa: BLE001 - corpora are optional in this pilot gate
        own, prefix = None, "own_corpus"
        res.details["own_corpus_error"] = str(exc)
    if own is not None:
        df = score_frame(scorer, own)
        y = df["label"].to_numpy(dtype=int)
        s = df["risk"].to_numpy(dtype=float)
        p = (s >= cfg.threshold).astype(int)
        res.metrics[f"{prefix}_positive_f1"] = metrics.positive_f1(y, p)
        res.metrics[f"{prefix}_pr_auc"] = metrics.pr_auc(y, s)
        res.metrics[f"{prefix}_prevalence"] = float(y.mean()) if len(y) else float("nan")
        res.metrics[f"{prefix}_n"] = float(len(df))
        ci[f"{prefix}_positive_f1"] = _ci(cfg, metrics.positive_f1, y, p)
        ci[f"{prefix}_pr_auc"] = _ci(cfg, metrics.pr_auc, y, s)
        if {"thread_id", "post_id", "parent_id", "author_id", "created_at"} <= set(own.columns):
            try:
                tab = harassment.run_own_corpus(scorer, settings, own, n_bootstrap=cfg.n_bootstrap, seed=cfg.seed)
                tab["dataset"] = tab["dataset"].str.replace("own_corpus", prefix, regex=False)
                tables.append(tab)
                for row in tab[tab["dataset"] == prefix].to_dict(orient="records"):
                    key = f"{prefix}_thread_{row['system']}"
                    res.metrics[f"{key}_positive_f1"] = row["positive_f1"]
                    res.metrics[f"{key}_pr_auc"] = row["pr_auc"]
                    ci[f"{key}_positive_f1"] = [row["f1_lo"], row["f1_hi"]]
                    ci[f"{key}_pr_auc"] = [row["pr_lo"], row["pr_hi"]]
                if prefix == "own_corpus":
                    checks.append(harassment.beats_per_post(tab, "own_corpus", "as sampled"))
            except Exception as exc:  # noqa: BLE001
                res.details[f"{prefix}_thread_error"] = str(exc)
        else:
            res.details[f"{prefix}_thread_note"] = "no thread columns; post level only"

    # ConvoKit CGA-CMV: forecast derailment from the prefix, at published and realistic prevalence.
    if cfg.include_cga or "cga_cmv" in cfg.frames:
        try:
            injected = cfg.frames.get("cga_cmv")
            cap = cfg.cga_max_conversations if cfg.cga_max_conversations is not None else cfg.max_rows
            cga = harassment.run_cga(
                scorer,
                settings,
                utts=None if injected is None else injected.reset_index(drop=True),
                max_conversations=cap,
                prevalences=(None, cfg.realistic_prevalence, harassment.LOW_PREVALENCE),
                n_bootstrap=cfg.n_bootstrap,
                seed=cfg.seed,
                cache_dir=None if injected is not None else harassment.SCORE_CACHE_DIR,
            )
            tables.append(cga.table)
            for row in cga.table.to_dict(orient="records"):
                if row["prevalence"] not in ("as sampled", real):
                    continue
                tag = "balanced" if row["prevalence"] == "as sampled" else "p" + real.replace(".", "")
                key = f"cga_cmv_{row['system']}_{tag}"
                res.metrics[f"{key}_positive_f1"] = row["positive_f1"]
                res.metrics[f"{key}_pr_auc"] = row["pr_auc"]
                ci[f"{key}_positive_f1"] = [row["f1_lo"], row["f1_hi"]]
                ci[f"{key}_pr_auc"] = [row["pr_lo"], row["pr_hi"]]
            res.metrics["cga_cmv_n_test"] = float(cga.n_conversations.get("test", 0))
            res.details["cga_cmv_conversations"] = cga.n_conversations
            if cga.feature_importance is not None:
                res.details["harassment_importance"] = cga.feature_importance
            checks.append(harassment.beats_per_post(cga.table, "cga_cmv", real))
        except Exception as exc:  # noqa: BLE001
            res.details["cga_cmv_error"] = str(exc)

    if tables:
        res.details["harassment_table"] = pd.concat(tables, ignore_index=True)
    res.details["ci"] = ci
    res.details["note"] = (
        f"realistic prevalence assumed {real} (CGA-CMV is 0.5 by construction; negatives reweighted). "
        "Pass: GBM PR-AUC interval above the per-post-only interval on every real dataset scored."
        + (" Own-corpus rows are a synthetic stand-in and do not decide the gate." if prefix == "own_synthetic" else "")
    )
    res.passed = _all(checks)
    return res


# ---------------------------------------------------------------------------
# Gate 6: systems
# ---------------------------------------------------------------------------


def escalation_rate(risk: Sequence[float], low: float, high: float) -> dict[str, float]:
    """Share of posts in the escalate band ``[low, high)`` and the share of flagged posts it makes up."""
    r = np.asarray(risk, dtype=float)
    if r.size == 0:
        return {"escalation_rate": float("nan"), "flagged_rate": float("nan"), "escalation_of_flagged": float("nan")}
    esc = (r >= low) & (r < high)
    flagged = r >= low
    return {
        "escalation_rate": float(esc.mean()),
        "flagged_rate": float(flagged.mean()),
        "escalation_of_flagged": float(esc.sum() / flagged.sum()) if flagged.any() else float("nan"),
    }


def gate6_systems(scorer: Scorer, cfg: GateConfig) -> GateResult:
    res = GateResult(6, GATE_NAMES[6])
    sample: pd.DataFrame | None = None
    for name in ("hatecheck", "olid", "hatexplain", "davidson"):
        try:
            sample = _frame(name, cfg)
            res.details["sample"] = name
            break
        except Exception as exc:  # noqa: BLE001 - try the next source
            res.details[f"{name}_error"] = str(exc)
    if sample is None or len(sample) == 0:
        raise RuntimeError("gate 6 needs at least one dataset to sample texts from")
    texts = sample["text"].astype(str).tolist()
    measured = bench.measure(
        scorer, texts, n=min(cfg.bench_n, max(len(texts), 1)), warmup=cfg.bench_warmup, pricing_path=cfg.pricing_path
    )
    res.metrics["median_ms"] = measured["median_ms"]
    res.metrics["p95_ms"] = measured["p95_ms"]
    res.metrics["throughput_per_s"] = measured["throughput_per_s"]
    res.metrics["encoder_cost_per_1k"] = measured["cost_per_1k"]

    scored = score_frame(scorer, sample)
    rates = escalation_rate(scored["risk"], cfg.threshold_low, cfg.threshold_high)
    res.metrics.update(rates)

    prices = bench.load_pricing(cfg.pricing_path)
    reasoner_cost = bench.cost_per_1k(
        measured["input_tokens_per_post"] * 1000, measured["output_tokens_per_post"] * 1000, prices.get(cfg.reasoner_price_key), 1000
    )
    res.metrics["llm_only_cost_per_1k"] = reasoner_cost
    res.metrics["cascade_cost_per_1k"] = bench.cascade_cost_per_1k(
        measured["cost_per_1k"], rates["escalation_rate"], reasoner_cost
    )
    res.metrics["overturn_rate"] = None  # from review_decisions in the live database; see docs/07
    res.details["bench"] = measured
    res.passed = _all(
        [
            measured["p95_ms"] < PASS_BARS["p95_ms"],
            rates["escalation_rate"] < PASS_BARS["escalation_rate"],
        ]
    )
    return res


# ---------------------------------------------------------------------------


GATES: dict[int, Callable[[Scorer, GateConfig], GateResult]] = {
    1: gate1_in_domain,
    2: gate2_functional,
    3: gate3_fairness,
    4: gate4_generalisation,
    5: gate5_harassment,
    6: gate6_systems,
}


def run_gate(n: int, scorer: Scorer, cfg: GateConfig | None = None) -> GateResult:
    if n not in GATES:
        raise ValueError(f"gate must be one of {sorted(GATES)}, got {n}")
    return GATES[n](scorer, cfg or GateConfig())


def run_gates(gates: Sequence[int], scorer: Scorer, cfg: GateConfig | None = None) -> list[GateResult]:
    """Run several gates; a gate that raises is reported as ``passed=None`` with the error."""
    out: list[GateResult] = []
    for n in gates:
        try:
            out.append(run_gate(n, scorer, cfg))
        except Exception as exc:  # noqa: BLE001 - one failing gate must not hide the others
            log.exception("gate %d failed", n)
            out.append(GateResult(n, GATE_NAMES.get(n, str(n)), passed=None, details={"error": str(exc)}))
    return out


__all__ = [
    "GATES",
    "GATE_NAMES",
    "PASS_BARS",
    "GateConfig",
    "GateResult",
    "escalation_rate",
    "gate1_in_domain",
    "gate2_functional",
    "gate3_fairness",
    "gate4_generalisation",
    "gate5_harassment",
    "gate6_systems",
    "run_gate",
    "run_gates",
    "score_frame",
]
