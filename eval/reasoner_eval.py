"""LLM-only evaluation of the Policy reasoner (Phase 2, docs/10-roadmap.md).

Runs the reasoner over a seeded sample of HateXplain test, HateCheck and OLID test, with
every answer cached on disk (``eval.llm_cache``), and reports per dataset: macro-F1 and
accuracy, invalid-JSON rate (first reply did not validate), fallback rate (no valid reply
after the repair prompt), tokens, cost per 1,000 posts from ``config/pricing.yaml``, and
median and p95 latency. Explanation plausibility of the quoted ``spans`` is scored against
HateXplain human rationales (``eval.plausibility``).

Examples::

    python -m eval.reasoner_eval --provider stub
    python -m eval.reasoner_eval --provider groq --n 300            # needs HHD_GROQ_API_KEY
    python -m eval.reasoner_eval --provider groq --max-new-calls 100  # spread over several days

Re-running the same command resumes: cached items are not sent again.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval import datasets, metrics
from eval.cascade import TASKS, llm_pred
from eval.llm_cache import (
    DEFAULT_CACHE_DIR,
    CachedReasoner,
    LLMRecord,
    build_reasoner,
    cost_per_1k,
    load_price,
    text_sha256,
)
from eval.plausibility import gold_mask, plausibility
from hhd.config import REPO_ROOT, get_settings

log = logging.getLogger("eval.reasoner_eval")

DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "phase2"
DEFAULT_SETS: tuple[str, ...] = ("hatexplain", "hatecheck", "olid")
PROVIDERS = ("stub", "groq", "anthropic", "openai", "local")


# ---------------------------------------------------------------------------
# Sample
# ---------------------------------------------------------------------------


def hatexplain_rationale_frame(
    rows: list[dict[str, Any]], names: Sequence[str] = ("hatespeech", "normal", "offensive")
) -> pd.DataFrame:
    """HateXplain rows with the majority label (ties dropped) plus tokens and the gold rationale mask."""
    base = datasets.hatexplain_frame(rows, tuple(names))
    by_id = {r.get("id"): r for r in rows}
    tokens: list[list[str]] = []
    gold: list[list[int] | None] = []
    for rid in base["id"]:
        row = by_id[rid]
        toks = [str(t) for t in row["post_tokens"]]
        tokens.append(toks)
        gold.append(gold_mask(list(row.get("rationales") or []), len(toks)))
    base["tokens"] = tokens
    base["gold_mask"] = gold
    return base


def load_hatexplain_rationales(split: str = "test") -> pd.DataFrame:
    ds = datasets._load_hf("Hate-speech-CNERG/hatexplain", "hatexplain", split=split)
    names: Sequence[str] = ("hatespeech", "normal", "offensive")
    try:
        names = tuple(ds.features["annotators"].feature["label"].names)
    except Exception:  # noqa: BLE001 - parquet conversion may drop ClassLabel metadata
        pass
    return hatexplain_rationale_frame(list(ds), names)


SAMPLE_LOADERS: dict[str, Callable[[], pd.DataFrame]] = {
    "hatexplain": load_hatexplain_rationales,
    "hatecheck": lambda: datasets.load_hatecheck(max_rows=None),
    "olid": lambda: datasets.load_olid(max_rows=None),
}


def _y(name: str, df: pd.DataFrame) -> np.ndarray:
    col = "label3" if TASKS[name] == "hate3" else "label"
    return df[col].to_numpy(dtype=int)


def build_sample(
    n_total: int,
    seed: int = 0,
    names: Sequence[str] = DEFAULT_SETS,
    frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Seeded sample of ``n_total`` posts split evenly over ``names`` (remainder to the first sets).

    Each frame gets ``y`` (the task label) and ``sha`` (text hash, the cache key). ``frames``
    injects full datasets (tests); otherwise the local parquet files or HF downloads are used.
    """
    frames = frames or {}
    out: dict[str, pd.DataFrame] = {}
    k = len(names)
    for i, name in enumerate(names):
        if name not in TASKS:
            raise SystemExit(f"unknown dataset {name!r}; choose from {', '.join(TASKS)}")
        n = n_total // k + (1 if i < n_total % k else 0)
        full = frames[name] if name in frames else SAMPLE_LOADERS[name]()
        full = full[full["text"].astype(str).str.strip() != ""]
        df = datasets.subsample(full, n, seed=seed).copy()
        df["text"] = df["text"].astype(str)
        df["y"] = _y(name, df)
        df["sha"] = [text_sha256(t) for t in df["text"]]
        out[name] = df.reset_index(drop=True)
    return out


def all_texts(sample: dict[str, pd.DataFrame]) -> list[str]:
    return [t for df in sample.values() for t in df["text"].tolist()]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _pct(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if len(values) else float("nan")


def llm_metrics(
    name: str,
    df: pd.DataFrame,
    records: dict[str, LLMRecord],
    price: dict[str, float] | None,
) -> dict[str, float]:
    """LLM-only metrics for one dataset over the items that have a cached answer."""
    have = [s in records for s in df["sha"]]
    sub = df[have]
    recs = [records[s] for s in sub["sha"]]
    n = len(recs)
    out: dict[str, float] = {"n_sampled": float(len(df)), "n_scored": float(n)}
    if n == 0:
        return out
    y = sub["y"].to_numpy(dtype=int)
    p = np.asarray([llm_pred(TASKS[name], r.output) for r in recs], dtype=int)
    out["macro_f1"] = metrics.macro_f1(y, p)
    out["accuracy"] = metrics.accuracy(y, p)
    out["invalid_json_rate"] = float(np.mean([not r.first_attempt_valid for r in recs]))
    out["fallback_rate"] = float(np.mean([r.fallback for r in recs]))
    out["input_tokens_mean"] = float(np.mean([r.input_tokens for r in recs]))
    out["output_tokens_mean"] = float(np.mean([r.output_tokens for r in recs]))
    out["cached_input_share"] = float(
        sum(r.cached_input_tokens for r in recs) / max(1, sum(r.input_tokens for r in recs))
    )
    out.update(cost_per_1k(recs, price))
    lat = [r.latency_ms for r in recs]
    out["median_ms"] = _pct(lat, 50)
    out["p95_ms"] = _pct(lat, 95)
    if TASKS[name] == "hate":
        hateful = y == 1
        out["hateful_accuracy"] = metrics.accuracy(y[hateful], p[hateful]) if hateful.any() else float("nan")
        out["non_hateful_accuracy"] = (
            metrics.accuracy(y[~hateful], p[~hateful]) if (~hateful).any() else float("nan")
        )
    return out


def plausibility_metrics(df: pd.DataFrame, records: dict[str, LLMRecord]) -> dict[str, float]:
    """Plausibility on HateXplain posts with a gold rationale and a cached answer."""
    items = []
    for _, row in df.iterrows():
        gold = row.get("gold_mask")
        rec = records.get(row["sha"])
        if gold is None or rec is None or not isinstance(gold, list | np.ndarray):
            continue
        items.append((list(row["tokens"]), list(gold), list(rec.output.spans)))
    return plausibility(items)


def overall_metrics(
    per_set: dict[str, dict[str, float]], records: list[LLMRecord], price: dict[str, float] | None
) -> dict[str, float]:
    scored = [m for m in per_set.values() if m.get("n_scored")]
    out: dict[str, float] = {"n_scored": float(len(records))}
    if not scored or not records:
        return out
    out["macro_f1_mean"] = float(np.mean([m["macro_f1"] for m in scored]))
    out["accuracy_mean"] = float(np.mean([m["accuracy"] for m in scored]))
    out["invalid_json_rate"] = float(np.mean([not r.first_attempt_valid for r in records]))
    out["fallback_rate"] = float(np.mean([r.fallback for r in records]))
    out["input_tokens_total"] = float(sum(r.input_tokens for r in records))
    out["output_tokens_total"] = float(sum(r.output_tokens for r in records))
    out.update(cost_per_1k(records, price))
    lat = [r.latency_ms for r in records]
    out["median_ms"] = _pct(lat, 50)
    out["p95_ms"] = _pct(lat, 95)
    return out


@dataclass
class ReasonerEvalResult:
    meta: dict[str, Any]
    per_set: dict[str, dict[str, float]]
    overall: dict[str, float]
    plausibility: dict[str, float]
    notes: list[str] = field(default_factory=list)

    def flat_metrics(self) -> dict[str, float]:
        flat: dict[str, float] = {}
        for name, m in self.per_set.items():
            for k, v in m.items():
                flat[f"{name}_{k}"] = v
        flat.update({f"overall_{k}": v for k, v in self.overall.items()})
        flat.update({f"plausibility_{k}": v for k, v in self.plausibility.items()})
        return {k: float(v) for k, v in flat.items() if isinstance(v, int | float) and np.isfinite(v)}


def evaluate(
    sample: dict[str, pd.DataFrame],
    cached: CachedReasoner,
    price_key: str | None = None,
    meta: dict[str, Any] | None = None,
) -> ReasonerEvalResult:
    """Score every sampled text (cache first), then compute the report numbers."""
    records = cached.judge_many(all_texts(sample))
    key, price = load_price(cached.provider_name, cached.model, price_key)
    per_set = {name: llm_metrics(name, df, records, price) for name, df in sample.items()}
    used = {s for df in sample.values() for s in df["sha"] if s in records}
    overall = overall_metrics(per_set, [records[s] for s in used], price)
    plaus = plausibility_metrics(sample["hatexplain"], records) if "hatexplain" in sample else {}
    notes: list[str] = []
    n_total = sum(len(df) for df in sample.values())
    if len(used) < n_total:
        notes.append(
            f"{n_total - len(used)} of {n_total} sampled posts have no reasoner answer yet "
            f"({cached.stopped or 'provider errors'}); re-run the same command to resume."
        )
    if price is None:
        notes.append(f"no pricing row for {cached.provider_name}/{cached.model}; pass --price-key.")
    full_meta = {
        "provider": cached.provider_name,
        "model": cached.model,
        "policy_version": cached.policy_version,
        "price_key": key,
        "cache_file": cached.cache.path.relative_to(REPO_ROOT).as_posix()
        if cached.cache.path.is_relative_to(REPO_ROOT)
        else str(cached.cache.path),
        "new_calls": cached.new_calls,
        "cache_hits": cached.hits,
        "provider_errors": cached.errors,
        "stopped": cached.stopped,
        **(meta or {}),
    }
    return ReasonerEvalResult(full_meta, per_set, overall, plaus, notes)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if not np.isfinite(v):
            return "n/a"
        return f"{v:.{digits}f}"
    return str(v)


def to_markdown(res: ReasonerEvalResult) -> str:
    m = res.meta
    lines = [
        f"# Reasoner evaluation: {m['provider']} {m['model']}",
        "",
        f"Date {m.get('date', '')}; policy {m['policy_version']}; seed {m.get('seed')}; "
        f"sample {m.get('n')} posts over {', '.join(res.per_set)}. "
        f"New calls this run {m['new_calls']}, cache hits {m['cache_hits']}. "
        f"Prices from `config/pricing.yaml` row `{m.get('price_key')}` (USD per 1M tokens).",
        "",
        "The reasoner sees the post text only (no fast-tier scores), so these are LLM-only numbers. "
        "HateXplain is scored 3-class (hate, offensive, normal); HateCheck as hateful versus not; "
        "OLID as offensive versus not.",
        "",
        "| Dataset | n | Macro-F1 | Accuracy | Invalid JSON | Fallback | In tok/post | Out tok/post | $ per 1k | $ per 1k (cached) | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in res.per_set.items():
        lines.append(
            f"| {name} | {int(s.get('n_scored', 0))}/{int(s.get('n_sampled', 0))} | {_fmt(s.get('macro_f1'))} | "
            f"{_fmt(s.get('accuracy'))} | {_fmt(s.get('invalid_json_rate'))} | {_fmt(s.get('fallback_rate'))} | "
            f"{_fmt(s.get('input_tokens_mean'), 0)} | {_fmt(s.get('output_tokens_mean'), 0)} | "
            f"{_fmt(s.get('cost_per_1k'), 4)} | {_fmt(s.get('cost_per_1k_cached'), 4)} | "
            f"{_fmt(s.get('median_ms'), 0)} | {_fmt(s.get('p95_ms'), 0)} |"
        )
    o = res.overall
    lines.append(
        f"| **all** | {int(o.get('n_scored', 0))} | {_fmt(o.get('macro_f1_mean'))} (mean) | {_fmt(o.get('accuracy_mean'))} (mean) | "
        f"{_fmt(o.get('invalid_json_rate'))} | {_fmt(o.get('fallback_rate'))} | | | {_fmt(o.get('cost_per_1k'), 4)} | "
        f"{_fmt(o.get('cost_per_1k_cached'), 4)} | {_fmt(o.get('median_ms'), 0)} | {_fmt(o.get('p95_ms'), 0)} |"
    )
    hc = res.per_set.get("hatecheck")
    if hc and "hateful_accuracy" in hc:
        lines += [
            "",
            f"HateCheck hateful-case accuracy {_fmt(hc['hateful_accuracy'])}, non-hateful {_fmt(hc['non_hateful_accuracy'])}.",
        ]
    if res.plausibility:
        p = res.plausibility
        lines += [
            "",
            "## Explanation plausibility (HateXplain rationales)",
            "",
            "Quoted `spans` mapped to HateXplain tokens and compared with the annotators' majority rationale "
            "(token mask averaged over annotators, binarised at 0.5), as in the HateXplain paper. "
            "Target from docs/07: IoU-F1 at least 0.30.",
            "",
            "| Posts with gold rationale | IoU-F1 | Token P | Token R | Token F1 | Posts with spans | Spans found in text |",
            "|---|---|---|---|---|---|---|",
            f"| {int(p.get('n', 0))} | {_fmt(p.get('iou_f1'))} | {_fmt(p.get('token_precision'))} | {_fmt(p.get('token_recall'))} | "
            f"{_fmt(p.get('token_f1'))} | {_fmt(p.get('span_coverage'))} | {_fmt(p.get('span_located_rate'))} |",
        ]
    if res.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in res.notes]
    lines += ["", f"Cache: `{m['cache_file']}`.", ""]
    return "\n".join(lines)


def write_report(res: ReasonerEvalResult, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"reasoner-eval-{res.meta['provider']}-{res.meta['model'].replace('/', '_')}-{res.meta.get('date', '')}"
    md = out_dir / f"{stem}.md"
    js = out_dir / f"{stem}.json"
    md.write_text(to_markdown(res), encoding="utf-8")
    payload = {
        "meta": res.meta,
        "per_set": res.per_set,
        "overall": res.overall,
        "plausibility": res.plausibility,
        "notes": res.notes,
    }
    js.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return md, js


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_reasoner_args(p: argparse.ArgumentParser) -> None:
    """Options shared with ``eval.cascade_ablation``."""
    p.add_argument("--provider", choices=PROVIDERS, default=None, help="default: HHD_REASONER_PROVIDER")
    p.add_argument("--model", default=None, help="default: HHD_REASONER_MODEL (Groq: openai/gpt-oss-20b)")
    p.add_argument(
        "--n", type=int, default=300, help="sampled posts in total, split evenly over the datasets"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--datasets", nargs="*", default=list(DEFAULT_SETS), choices=list(TASKS))
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--max-new-calls", type=int, default=None, help="stop after this many uncached LLM calls")
    p.add_argument(
        "--cache-only", action="store_true", help="never call the provider; use cached answers only"
    )
    p.add_argument(
        "--retry-fallbacks", action="store_true", help="call again for cached items that fell back"
    )
    p.add_argument(
        "--rpm", type=float, default=None, help="Groq requests per minute (default: the model's limit)"
    )
    p.add_argument("--no-json-mode", action="store_true", help="do not send response_format=json_object")
    p.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    p.add_argument("--price-key", default=None, help="config/pricing.yaml row to price tokens with")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")


def make_cached_reasoner(args: argparse.Namespace) -> CachedReasoner:
    settings = get_settings()
    reasoner = build_reasoner(
        settings,
        provider=args.provider,
        model=args.model,
        rpm=args.rpm,
        json_mode=False if args.no_json_mode else None,
        reasoning_effort=args.reasoning_effort,
    )
    return CachedReasoner(
        reasoner,
        cache_dir=args.cache_dir,
        max_new_calls=args.max_new_calls,
        retry_fallbacks=args.retry_fallbacks,
        cache_only=args.cache_only,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m eval.reasoner_eval", description="LLM-only reasoner evaluation."
    )
    add_reasoner_args(p)
    p.add_argument("--json", action="store_true", help="print the result as JSON instead of Markdown")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    cached = make_cached_reasoner(args)
    sample = build_sample(args.n, seed=args.seed, names=args.datasets)
    meta = {
        "date": date.today().isoformat(),
        "seed": args.seed,
        "n": args.n,
        "datasets": " ".join(args.datasets),
    }
    res = evaluate(sample, cached, price_key=args.price_key, meta=meta)
    md, js = write_report(res, Path(args.out_dir))
    log.info("wrote %s", md)

    if not args.no_mlflow:
        from eval import tracking

        run_id = tracking.log_run(
            run_name=f"reasoner-{res.meta['provider']}-{res.meta['model'].replace('/', '_')}",
            params={k: v for k, v in res.meta.items() if k != "cache_file"},
            metrics=res.flat_metrics(),
            artifacts=[md, js],
            experiment="reasoner",
            tags={"phase": "2", "policy_version": str(res.meta["policy_version"])},
        )
        if run_id:
            log.info("mlflow run %s", run_id)

    if args.json:
        sys.stdout.write(js.read_text(encoding="utf-8") + "\n")
    else:
        sys.stdout.write(md.read_text(encoding="utf-8"))
    return 0 if not cached.stopped or res.overall.get("n_scored") else 1


if __name__ == "__main__":
    raise SystemExit(main())
