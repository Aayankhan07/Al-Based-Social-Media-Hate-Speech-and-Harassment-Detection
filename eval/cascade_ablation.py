"""Cascade ablation and threshold sweep (Phase 2, docs/07-evaluation-plan.md Gate 6 configurations).

On the same seeded sample as ``eval.reasoner_eval`` it compares

* **encoder-only**: the encoder's own prediction for every post;
* **cascade** at two escalation bands: the configured router thresholds
  (``config/thresholds.yaml`` and settings, per-target rows included) and an alternative
  global band (``--alt-low``/``--alt-high``). The encoder decides outside the band
  ``low <= risk < high``; the reasoner decides inside it;
* **LLM-only**: the reasoner's decision for every post.

The whole sample is scored by the reasoner once (cached on disk), so the cascades and the
sweep over a grid of ``(low, high)`` pairs cost no further LLM calls. Each configuration
reports macro-F1 (mean over datasets), accuracy, the share of the encoder-to-LLM gap the
cascade recovers, escalation rate, cost per 1,000 posts and median/p95 latency per post
(encoder latency measured one post at a time; LLM latency as recorded when the answer was
first produced, pacing waits excluded).

Exit gate (docs/10-roadmap.md Phase 2): the cascade recovers most of LLM-only accuracy at
under 40% escalation. "Most" is operationalised as recovering at least ``--recover-bar``
(default 0.5) of the macro-F1 gap between encoder-only and LLM-only; when LLM-only does not
beat the encoder there is nothing to recover and the gate is reported as not met.

Example::

    python -m eval.cascade_ablation --encoder fake --provider stub
    python -m eval.cascade_ablation --encoder hf --provider groq --n 300
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval import bench, metrics
from eval.cascade import TASKS, encoder_pred, escalate_mask, llm_pred
from eval.llm_cache import CachedReasoner, LLMRecord, cost_per_1k, load_price
from eval.reasoner_eval import (
    add_reasoner_args,
    all_texts,
    build_sample,
    make_cached_reasoner,
)
from hhd.config import Settings, get_settings
from hhd.router import Router
from hhd.schemas import Scorer

log = logging.getLogger("eval.cascade_ablation")

ESCALATION_BAR = bench.ESCALATION_TARGET  # 0.40
DEFAULT_ALT = (0.50, 0.85)
SWEEP_GRID = tuple(round(x, 2) for x in np.arange(0.0, 1.0001, 0.05))


# ---------------------------------------------------------------------------
# Per-item table
# ---------------------------------------------------------------------------


def score_items(
    sample: dict[str, pd.DataFrame],
    encoder: Scorer,
    records: dict[str, LLMRecord],
    router: Router,
) -> pd.DataFrame:
    """One row per sampled post with encoder and LLM predictions, risk, bands and latencies.

    The encoder is timed one post at a time (batch size 1, as Gate 6 measures latency).
    """
    rows: list[dict[str, Any]] = []
    for name, df in sample.items():
        task = TASKS[name]
        for text, y, sha in zip(df["text"], df["y"], df["sha"], strict=True):
            t0 = time.perf_counter()
            rec = encoder.score_texts([text])[0]
            enc_ms = (time.perf_counter() - t0) * 1000.0
            llm = records.get(sha)
            rows.append(
                {
                    "dataset": name,
                    "sha": sha,
                    "y": int(y),
                    "enc_pred": encoder_pred(task, rec),
                    "risk": float(rec.risk),
                    "config_escalate": router.route(rec).band == "escalate",
                    "enc_ms": enc_ms,
                    "has_llm": llm is not None,
                    "llm_pred": llm_pred(task, llm.output) if llm is not None else -1,
                    "llm_ms": llm.latency_ms if llm is not None else float("nan"),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Configuration metrics
# ---------------------------------------------------------------------------


@dataclass
class ConfigResult:
    name: str
    escalation_rate: float
    macro_f1: float
    accuracy: float
    per_set: dict[str, float]
    cost_per_1k: float
    cost_per_1k_cached: float
    median_ms: float
    p95_ms: float
    low: float | None = None
    high: float | None = None
    recovered_gap: float = float("nan")
    ratio_to_llm: float = float("nan")

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def evaluate_config(
    name: str,
    table: pd.DataFrame,
    escalate: np.ndarray,
    records: dict[str, LLMRecord],
    llm_price: dict[str, float] | None,
    encoder_cost_per_1k: float = 0.0,
    use_encoder: bool = True,
    low: float | None = None,
    high: float | None = None,
) -> ConfigResult:
    """Final prediction = LLM where ``escalate`` else encoder. ``use_encoder=False`` is LLM-only
    (no encoder latency or cost)."""
    esc = np.asarray(escalate, dtype=bool)
    pred = np.where(esc, table["llm_pred"].to_numpy(dtype=int), table["enc_pred"].to_numpy(dtype=int))
    per_set: dict[str, float] = {}
    for ds, idx in table.groupby("dataset", sort=False).indices.items():
        per_set[ds] = metrics.macro_f1(table["y"].to_numpy(dtype=int)[idx], pred[idx])
    y = table["y"].to_numpy(dtype=int)
    n = len(table)
    llm_ms = np.nan_to_num(table["llm_ms"].to_numpy(dtype=float))
    lat = (table["enc_ms"].to_numpy(dtype=float) if use_encoder else 0.0) + np.where(esc, llm_ms, 0.0)
    esc_records = [records[s] for s, e in zip(table["sha"], esc, strict=True) if e and s in records]
    llm_cost = cost_per_1k(esc_records, llm_price, n_posts=n)
    enc_cost = encoder_cost_per_1k if use_encoder else 0.0
    return ConfigResult(
        name=name,
        escalation_rate=float(esc.mean()) if n else float("nan"),
        macro_f1=float(np.mean(list(per_set.values()))) if per_set else float("nan"),
        accuracy=metrics.accuracy(y, pred),
        per_set=per_set,
        cost_per_1k=enc_cost + llm_cost["cost_per_1k"],
        cost_per_1k_cached=enc_cost + llm_cost["cost_per_1k_cached"],
        median_ms=float(np.median(lat)) if n else float("nan"),
        p95_ms=float(np.percentile(lat, 95)) if n else float("nan"),
        low=low,
        high=high,
    )


def add_recovery(results: list[ConfigResult], enc: ConfigResult, llm: ConfigResult) -> None:
    gap = llm.macro_f1 - enc.macro_f1
    for r in results:
        r.ratio_to_llm = r.macro_f1 / llm.macro_f1 if llm.macro_f1 else float("nan")
        r.recovered_gap = (r.macro_f1 - enc.macro_f1) / gap if gap > 0 else float("nan")


def sweep(
    table: pd.DataFrame,
    records: dict[str, LLMRecord],
    llm_price: dict[str, float] | None,
    enc: ConfigResult,
    llm: ConfigResult,
    grid: tuple[float, ...] = SWEEP_GRID,
) -> pd.DataFrame:
    """Escalation rate against cascade macro-F1 for every ``low < high`` pair on ``grid``."""
    rows: list[dict[str, Any]] = []
    risk = table["risk"].to_numpy(dtype=float)
    for low in grid:
        for high in grid:
            if high <= low:
                continue
            r = evaluate_config(
                f"sweep {low:.2f}-{high:.2f}",
                table,
                escalate_mask(risk, low, high),
                records,
                llm_price,
                enc_cost(enc),
                low=low,
                high=high,
            )
            add_recovery([r], enc, llm)
            rows.append(
                {
                    "low": low,
                    "high": high,
                    "escalation_rate": r.escalation_rate,
                    "macro_f1": r.macro_f1,
                    "accuracy": r.accuracy,
                    "recovered_gap": r.recovered_gap,
                    "ratio_to_llm": r.ratio_to_llm,
                    "cost_per_1k": r.cost_per_1k,
                    "p95_ms": r.p95_ms,
                }
            )
    return pd.DataFrame(rows)


def enc_cost(enc: ConfigResult) -> float:
    return enc.cost_per_1k if np.isfinite(enc.cost_per_1k) else 0.0


def frontier(
    sw: pd.DataFrame, buckets: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0)
) -> pd.DataFrame:
    """Best sweep point (highest macro-F1, then lowest escalation) under each escalation cap."""
    rows = []
    for cap in buckets:
        ok = sw[sw["escalation_rate"] <= cap + 1e-9]
        if ok.empty:
            continue
        best = ok.sort_values(["macro_f1", "escalation_rate"], ascending=[False, True]).iloc[0]
        rows.append({"max_escalation": cap, **best.to_dict()})
    return pd.DataFrame(rows)


def gate_verdict(
    cascades: list[ConfigResult], enc: ConfigResult, llm: ConfigResult, recover_bar: float
) -> tuple[bool, str]:
    if not llm.macro_f1 > enc.macro_f1:
        return False, (
            f"not met: LLM-only macro-F1 {llm.macro_f1:.3f} does not beat encoder-only {enc.macro_f1:.3f}, "
            "so there is no accuracy for the cascade to recover"
        )
    ok = [c for c in cascades if c.escalation_rate < ESCALATION_BAR and c.recovered_gap >= recover_bar]
    if ok:
        best = max(ok, key=lambda c: c.recovered_gap)
        return True, (
            f"met: {best.name} recovers {best.recovered_gap:.0%} of the encoder-to-LLM gap "
            f"({best.ratio_to_llm:.0%} of LLM-only macro-F1) at {best.escalation_rate:.0%} escalation"
        )
    parts = ", ".join(
        f"{c.name}: {c.recovered_gap:.0%} recovered at {c.escalation_rate:.0%} escalation" for c in cascades
    )
    return (
        False,
        f"not met (needs >= {recover_bar:.0%} recovered at < {ESCALATION_BAR:.0%} escalation): {parts}",
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


@dataclass
class AblationResult:
    meta: dict[str, Any]
    configs: list[ConfigResult]
    sweep: pd.DataFrame
    frontier: pd.DataFrame
    gate_met: bool
    gate_message: str
    notes: list[str] = field(default_factory=list)

    def flat_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {"gate_met": 1.0 if self.gate_met else 0.0}
        for c in self.configs:
            key = (
                c.name.replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "").replace(".", "")
            )
            for m in (
                "macro_f1",
                "accuracy",
                "escalation_rate",
                "recovered_gap",
                "ratio_to_llm",
                "cost_per_1k",
                "median_ms",
                "p95_ms",
            ):
                v = getattr(c, m)
                if v is not None and np.isfinite(v):
                    out[f"{key}_{m}"] = float(v)
        return out


def run_ablation(
    sample: dict[str, pd.DataFrame],
    encoder: Scorer,
    cached: CachedReasoner,
    settings: Settings,
    alt: tuple[float, float] = DEFAULT_ALT,
    recover_bar: float = 0.5,
    price_key: str | None = None,
    encoder_price_key: str = bench.ENCODER_PRICE_KEY,
    meta: dict[str, Any] | None = None,
) -> AblationResult:
    records = cached.judge_many(all_texts(sample))
    router = Router(settings)
    table = score_items(sample, encoder, records, router)
    notes: list[str] = []
    missing = int((~table["has_llm"]).sum())
    if missing:
        notes.append(
            f"{missing} of {len(table)} posts have no reasoner answer ({cached.stopped or 'provider errors'}); "
            "all configurations are computed on the covered posts only. Re-run to resume."
        )
        table = table[table["has_llm"]].reset_index(drop=True)
    if table.empty:
        raise SystemExit("no sampled post has a reasoner answer yet; nothing to compare")

    key, llm_price = load_price(cached.provider_name, cached.model, price_key)
    if llm_price is None:
        notes.append(
            f"no pricing row for {cached.provider_name}/{cached.model}; LLM cost is n/a (pass --price-key)."
        )
    enc_price = bench.load_pricing().get(encoder_price_key, {"input": 0.0, "output": 0.0})
    # The encoder runs on CPU; its token cost is zero at list price (encoder_cpu row).
    encoder_cost = bench.cost_per_1k(0, 0, enc_price, max(1, len(table)))

    n = len(table)
    none = np.zeros(n, dtype=bool)
    every = np.ones(n, dtype=bool)
    risk = table["risk"].to_numpy(dtype=float)
    row = router.row("default")
    enc = evaluate_config("encoder-only", table, none, records, llm_price, encoder_cost)
    llm = evaluate_config("LLM-only", table, every, records, llm_price, use_encoder=False)
    c_cfg = evaluate_config(
        f"cascade config ({row['low']:.2f}-{row['high']:.2f})",
        table,
        table["config_escalate"].to_numpy(dtype=bool),
        records,
        llm_price,
        encoder_cost,
        low=row["low"],
        high=row["high"],
    )
    c_alt = evaluate_config(
        f"cascade alt ({alt[0]:.2f}-{alt[1]:.2f})",
        table,
        escalate_mask(risk, *alt),
        records,
        llm_price,
        encoder_cost,
        low=alt[0],
        high=alt[1],
    )
    configs = [enc, c_cfg, c_alt, llm]
    add_recovery(configs, enc, llm)
    sw = sweep(table, records, llm_price, enc, llm)
    fr = frontier(sw)
    met, message = gate_verdict([c_cfg, c_alt], enc, llm, recover_bar)
    under = sw[(sw["escalation_rate"] < ESCALATION_BAR)]
    if not under.empty and llm.macro_f1 > enc.macro_f1:
        best = under.sort_values(["macro_f1", "escalation_rate"], ascending=[False, True]).iloc[0]
        notes.append(
            f"Best sweep point under {ESCALATION_BAR:.0%} escalation: low {best['low']:.2f}, high {best['high']:.2f}, "
            f"macro-F1 {best['macro_f1']:.3f}, {best['recovered_gap']:.0%} of the gap recovered at "
            f"{best['escalation_rate']:.0%} escalation."
        )
    full_meta = {
        "encoder": getattr(encoder, "model_version", "encoder"),
        "provider": cached.provider_name,
        "model": cached.model,
        "policy_version": cached.policy_version,
        "price_key": key,
        "n_posts": n,
        "new_calls": cached.new_calls,
        "cache_hits": cached.hits,
        "recover_bar": recover_bar,
        **(meta or {}),
    }
    return AblationResult(full_meta, configs, sw, fr, met, message, notes)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _f(v: Any, d: int = 3) -> str:
    if v is None:
        return ""
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{fv:.{d}f}" if np.isfinite(fv) else "n/a"


def _pct(v: Any) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return ""
    return f"{fv:.0%}" if np.isfinite(fv) else "n/a"


def to_markdown(res: AblationResult) -> str:
    m = res.meta
    sets = list(res.configs[0].per_set)
    lines = [
        f"# Cascade ablation: {m['encoder']} + {m['provider']} {m['model']}",
        "",
        f"Date {m.get('date', '')}; policy {m['policy_version']}; seed {m.get('seed')}; {m['n_posts']} posts "
        f"({', '.join(sets)}). New LLM calls this run {m['new_calls']}, cache hits {m['cache_hits']}. "
        f"LLM prices from `config/pricing.yaml` row `{m.get('price_key')}`.",
        "",
        "Macro-F1 is the mean of per-dataset macro-F1 (HateXplain 3-class, HateCheck hateful vs not, OLID offensive vs not). "
        "Recovered = share of the encoder-to-LLM macro-F1 gap the configuration closes. Latency per post: encoder "
        "measured at batch size 1, plus the recorded LLM latency for escalated posts.",
        "",
        "| Configuration | Escalation | Macro-F1 | "
        + " | ".join(sets)
        + " | Accuracy | Recovered | Of LLM-only | $ per 1k | $ per 1k (cached) | p50 ms | p95 ms |",
        "|---|---|---|" + "---|" * len(sets) + "---|---|---|---|---|---|---|",
    ]
    for c in res.configs:
        lines.append(
            f"| {c.name} | {_pct(c.escalation_rate)} | {_f(c.macro_f1)} | "
            + " | ".join(_f(c.per_set.get(s)) for s in sets)
            + f" | {_f(c.accuracy)} | {_pct(c.recovered_gap)} | {_pct(c.ratio_to_llm)} | {_f(c.cost_per_1k, 4)} | "
            f"{_f(c.cost_per_1k_cached, 4)} | {_f(c.median_ms, 1)} | {_f(c.p95_ms, 1)} |"
        )
    lines += [
        "",
        "## Exit gate",
        "",
        f"Cascade recovers most of LLM-only accuracy at under {ESCALATION_BAR:.0%} escalation: **{'MET' if res.gate_met else 'NOT MET'}** ({res.gate_message}).",
        "",
        "## Threshold sweep",
        "",
        f"{len(res.sweep)} (low, high) pairs on a 0.05 grid, using the cached LLM answers. Best pair under each escalation cap:",
        "",
        "| Max escalation | low | high | Escalation | Macro-F1 | Recovered | $ per 1k |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in res.frontier.iterrows():
        lines.append(
            f"| {_pct(r['max_escalation'])} | {_f(r['low'], 2)} | {_f(r['high'], 2)} | {_pct(r['escalation_rate'])} | "
            f"{_f(r['macro_f1'])} | {_pct(r['recovered_gap'])} | {_f(r['cost_per_1k'], 4)} |"
        )
    if res.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in res.notes]
    lines.append("")
    return "\n".join(lines)


def write_report(res: AblationResult, out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = str(res.meta["encoder"]).replace("/", "_")
    stem = f"cascade-ablation-{enc}-{res.meta['provider']}-{str(res.meta['model']).replace('/', '_')}-{res.meta.get('date', '')}"
    md = out_dir / f"{stem}.md"
    js = out_dir / f"{stem}.json"
    csv = out_dir / f"{stem}-sweep.csv"
    md.write_text(to_markdown(res), encoding="utf-8")
    res.sweep.to_csv(csv, index=False)
    payload = {
        "meta": res.meta,
        "configs": [c.as_dict() for c in res.configs],
        "gate_met": res.gate_met,
        "gate_message": res.gate_message,
        "frontier": res.frontier.to_dict(orient="records"),
        "notes": res.notes,
    }
    js.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return md, js, csv


def main(argv: list[str] | None = None) -> int:
    from eval.run import SCORERS, build_scorer

    p = argparse.ArgumentParser(
        prog="python -m eval.cascade_ablation", description="Encoder vs cascade vs LLM-only."
    )
    p.add_argument(
        "--encoder", choices=SCORERS, default="fake", help="encoder scorer, as in eval.run --scorer"
    )
    add_reasoner_args(p)
    p.add_argument("--alt-low", type=float, default=DEFAULT_ALT[0])
    p.add_argument("--alt-high", type=float, default=DEFAULT_ALT[1])
    p.add_argument(
        "--recover-bar", type=float, default=0.5, help="share of the encoder-to-LLM gap that counts as 'most'"
    )
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    if not 0.0 <= args.alt_low < args.alt_high <= 1.0:
        raise SystemExit("--alt-low and --alt-high must satisfy 0 <= low < high <= 1")

    settings = get_settings()
    encoder = build_scorer(args.encoder, settings)
    cached = make_cached_reasoner(args)
    sample = build_sample(args.n, seed=args.seed, names=args.datasets)
    meta = {"date": date.today().isoformat(), "seed": args.seed, "n": args.n, "encoder_kind": args.encoder}
    res = run_ablation(
        sample,
        encoder,
        cached,
        settings,
        alt=(args.alt_low, args.alt_high),
        recover_bar=args.recover_bar,
        price_key=args.price_key,
        meta=meta,
    )
    md, js, csv = write_report(res, Path(args.out_dir))
    log.info("wrote %s", md)

    if not args.no_mlflow:
        from eval import tracking

        run_id = tracking.log_run(
            run_name=f"cascade-{args.encoder}-{res.meta['provider']}-{str(res.meta['model']).replace('/', '_')}",
            params={k: v for k, v in res.meta.items()},
            metrics=res.flat_metrics(),
            artifacts=[md, js, csv],
            experiment="cascade",
            tags={"phase": "2", "policy_version": str(res.meta["policy_version"])},
        )
        if run_id:
            log.info("mlflow run %s", run_id)

    sys.stdout.write(md.read_text(encoding="utf-8"))
    sys.stdout.write(f"\nPhase 2 exit gate: {'MET' if res.gate_met else 'NOT MET'} - {res.gate_message}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
