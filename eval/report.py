"""Render gate results as the release table (docs/07-evaluation-plan.md, "Release table template").

``render(results, meta)`` returns Markdown; ``write_report`` saves it under
``reports/gates/<date>-<model_version>.md`` and returns the path. Model version,
policy version, threshold config version, data manifest hash, seeds and date are
printed above the table, as the plan requires.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from eval.gates import PASS_BARS, GateResult
from hhd.config import REPO_ROOT

DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "gates"

# (gate, row label, metric keys shown, pass bar text)
_ROWS: list[tuple[int, str, tuple[str, ...], str]] = [
    (1, "macro-F1, AUROC on HateXplain 3-class", ("hatexplain_macro_f1", "hatexplain_auroc"), "0.68"),
    (1, "macro-F1, AUROC on tweet_eval offensive", ("olid_macro_f1", "olid_auroc"), "0.80"),
    (2, "HateCheck accuracy overall / hateful / non-hateful", ("accuracy", "hateful_accuracy", "non_hateful_accuracy"), "80 / 75 / reported"),
    (
        2,
        "HateCheck named lines (negated, reclaimed, counter, identity)",
        ("line_negated_hate", "line_reclaimed_slurs", "line_counter_speech", "line_neutral_identity_mentions"),
        "each 50",
    ),
    (3, "bias score, min Subgroup AUC (Jigsaw identities)", ("bias_score", "min_subgroup_auc"), "0.88, 0.80"),
    (3, "AAE/SAE FPR ratio (Davidson)", ("aae_sae_ratio",), "1.5"),
    (4, "macro-F1 and drop on held-out sets", ("in_domain_macro_f1",), "reference pair"),
    (
        5,
        "post-level positive F1, PR-AUC (own corpus, or its synthetic stand-in)",
        ("own_corpus_positive_f1", "own_corpus_pr_auc", "own_synthetic_positive_f1", "own_synthetic_pr_auc"),
        "reported",
    ),
    (
        5,
        "CGA-CMV thread PR-AUC at realistic prevalence: per-post / rules / GBM",
        ("cga_cmv_per_post_p005_pr_auc", "cga_cmv_rules_p005_pr_auc", "cga_cmv_gbm_p005_pr_auc"),
        "GBM interval above per-post",
    ),
    (
        6,
        "$ per 1k, p50, p95, escalation, overturn",
        ("encoder_cost_per_1k", "median_ms", "p95_ms", "escalation_rate", "overturn_rate"),
        f"p95 < {PASS_BARS['p95_ms']:.0f} ms; escalation < {PASS_BARS['escalation_rate']:.0%}",
    ),
]


def fmt(value: Any, ci: Sequence[float] | None = None, digits: int = 3) -> str:
    """``0.712 [0.690, 0.734]``; ``n/a`` for None/NaN."""
    if value is None:
        return "n/a"
    if isinstance(value, float) and math.isnan(value):
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        s = f"{value:.{digits}f}"
        if ci and len(ci) == 2 and not any(math.isnan(float(c)) for c in ci):
            s += f" [{float(ci[0]):.{digits}f}, {float(ci[1]):.{digits}f}]"
        return s
    return str(value)


def _passed(value: bool | None) -> str:
    return "n/a" if value is None else ("yes" if value else "no")


def _metric_cell(res: GateResult, keys: Sequence[str]) -> str:
    cis: Mapping[str, Sequence[float]] = res.details.get("ci", {}) or {}
    parts: list[str] = []
    for k in keys:
        if k in res.metrics:
            parts.append(f"{k} {fmt(res.metrics[k], cis.get(k))}")
    if res.gate == 4:
        for k, v in res.metrics.items():
            if k.endswith("_macro_f1") and k != "in_domain_macro_f1":
                name = k[: -len("_macro_f1")]
                parts.append(f"{name} {fmt(v, cis.get(k))} (drop {fmt(res.metrics.get(f'{name}_drop'))})")
    return "; ".join(parts) if parts else "not run"


def _frame_md(df: pd.DataFrame, digits: int = 3) -> str:
    if df is None or len(df) == 0:
        return "_empty_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = [fmt(v, digits=digits) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(results: Sequence[GateResult], meta: Mapping[str, Any] | None = None, column: str = "Encoder-only") -> str:
    """Markdown report: header block, the release table, then per-gate detail sections."""
    meta = dict(meta or {})
    by_gate = {r.gate: r for r in results}
    out: list[str] = [f"# Release gates: {meta.get('model_version', 'unknown')}", ""]
    header_keys = [
        ("model_version", "Model version"),
        ("policy_version", "Policy version"),
        ("thresholds_version", "Threshold config"),
        ("manifest_hash", "Data manifest hash"),
        ("seed", "Seed"),
        ("date", "Date"),
        ("scorer", "Scorer"),
        ("max_rows", "Max rows per dataset"),
    ]
    for key, label in header_keys:
        if key in meta:
            out.append(f"- **{label}:** {meta[key]}")
    out.append("")
    out.append(f"| Gate | Metric | Pass bar | {column} | Pass |")
    out.append("|---|---|---|---|---|")
    for gate, label, keys, bar in _ROWS:
        res = by_gate.get(gate)
        if res is None:
            out.append(f"| {gate} | {label} | {bar} | not run | n/a |")
            continue
        if "error" in res.details:
            out.append(f"| {gate} | {label} | {bar} | error: {res.details['error']} | n/a |")
            continue
        out.append(f"| {gate} | {label} | {bar} | {_metric_cell(res, keys)} | {_passed(res.passed)} |")
    out.append("")
    overall = [r.passed for r in results if r.passed is not None]
    out.append(f"**All gated checks passed:** {_passed(all(overall) if overall else None)}")
    out.append("")

    for res in sorted(results, key=lambda r: r.gate):
        out.append(f"## Gate {res.gate}: {res.name}")
        out.append("")
        if "error" in res.details:
            out.append(f"Error: `{res.details['error']}`")
            out.append("")
            continue
        cis = res.details.get("ci", {}) or {}
        for k, v in res.metrics.items():
            out.append(f"- {k}: {fmt(v, cis.get(k))}")
        for key in ("named_lines", "per_functionality", "bias_table", "harassment_table", "harassment_importance"):
            df = res.details.get(key)
            if isinstance(df, pd.DataFrame):
                out.append("")
                out.append(f"### {key.replace('_', ' ')}")
                out.append("")
                out.append(_frame_md(df))
        if "bench" in res.details:
            hw = res.details["bench"].get("hardware", {})
            out.append("")
            out.append("Hardware: " + ", ".join(f"{k}={v}" for k, v in hw.items()))
        for key in ("note", "dialect"):
            if key in res.details:
                out.append("")
                out.append(f"_{res.details[key]}_")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def write_report(
    results: Sequence[GateResult],
    meta: Mapping[str, Any] | None = None,
    out_dir: str | Path = DEFAULT_REPORT_DIR,
    *,
    with_json: bool = True,
) -> Path:
    """Write ``<date>-<model_version>.md`` (and ``.json`` next to it) and return the Markdown path."""
    meta = dict(meta or {})
    meta.setdefault("date", date.today().isoformat())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{meta['date']}-{_safe(str(meta.get('model_version', 'model')))}"
    md_path = out / f"{stem}.md"
    md_path.write_text(render(results, meta), encoding="utf-8")
    if with_json:
        payload = {"meta": meta, "results": [r.as_dict() for r in results]}
        (out / f"{stem}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return md_path


__all__ = ["DEFAULT_REPORT_DIR", "fmt", "render", "write_report"]
