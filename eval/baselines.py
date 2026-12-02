"""Phase 0 baseline table (docs/10-roadmap.md, Phase 0 weeks 2 and 3).

Runs each reference scorer through Gates 1, 2, 3, 4 and 6, adds two binary settings
(strict hate vs rest, and the hate vs normal setting of the cardiffnlp model card), writes
one Markdown table to ``reports/baselines/`` and logs every scorer to MLflow.

    python -m eval.baselines --scorers hf detoxify omni --max-rows 2000

Published reference (cardiffnlp/twitter-roberta-base-hate-latest model card, macro-F1):
HateXplain 0.845, Davidson ("Automated Hate Speech Detection") 0.925. The card's binary
setting removes the offensive class (hate vs normal / neither); with offensive kept as
not-hate the same model scores far lower, so both settings are reported. The published
numbers come from the authors' own test splits of datasets the model was trained on, so
the comparison checks the harness is wired correctly, not generalisation.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import date
from pathlib import Path
from typing import Any

from eval import datasets, metrics, tracking
from eval.gates import GateConfig, GateResult, _frame, run_gates, score_frame
from eval.run import build_scorer, manifest_hash
from hhd.config import REPO_ROOT, get_settings
from hhd.schemas import Scorer

log = logging.getLogger("eval.baselines")

REPORT_DIR = REPO_ROOT / "reports" / "baselines"
PUBLISHED: dict[str, dict[str, float]] = {
    "hf": {"hatexplain_card_macro_f1": 0.845, "davidson_card_macro_f1": 0.925},
}
WITHIN_POINTS = 0.05  # "within a few points" of the published number
DEFAULT_GATES = (1, 2, 3, 4, 6)
HATE3_HATE = 0  # label3 index of "hate"


HATE3_OFFENSIVE = 1


def binary_hate_metrics(scorer: Scorer, cfg: GateConfig) -> dict[str, float]:
    """Two binary settings per dataset:

    - ``binary``: hate vs rest, offensive counted as not-hate (strict; what deployment faces);
    - ``card``: hate vs normal with offensive rows removed, the cardiffnlp card's setting.
      Davidson is 77% offensive, so this frame is sampled from the full dataset.
    """
    out: dict[str, float] = {}
    for name in ("hatexplain", "davidson"):
        df = score_frame(scorer, _frame(name, cfg))
        y = (df["label3"].to_numpy(dtype=int) == HATE3_HATE).astype(int)
        p = df["pred_hate"].to_numpy(dtype=int)
        out[f"{name}_binary_macro_f1"] = metrics.macro_f1(y, p)
        out[f"{name}_binary_auroc"] = metrics.auroc(y, df["p_hate"].to_numpy(dtype=float))
        out[f"{name}_binary_n"] = float(len(df))

        full = _frame(name, GateConfig(max_rows=None, frames=cfg.frames))
        card = datasets.subsample(full[full["label3"] != HATE3_OFFENSIVE], cfg.max_rows, seed=cfg.seed)
        cs = score_frame(scorer, card)
        yc = (cs["label3"].to_numpy(dtype=int) == HATE3_HATE).astype(int)
        pc = cs["pred_hate"].to_numpy(dtype=int)
        out[f"{name}_card_macro_f1"] = metrics.macro_f1(yc, pc)
        out[f"{name}_card_accuracy"] = metrics.accuracy(yc, pc)
        out[f"{name}_card_n"] = float(len(cs))
    return out


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def render_table(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    cols = [
        ("scorer", "Scorer"),
        ("hatexplain_card_macro_f1", "HateXplain hate-vs-normal F1"),
        ("davidson_card_macro_f1", "Davidson hate-vs-neither F1"),
        ("hatexplain_binary_macro_f1", "HateXplain hate-vs-rest F1"),
        ("davidson_binary_macro_f1", "Davidson hate-vs-rest F1"),
        ("g1_hatexplain_macro_f1", "HateXplain 3-class F1 (bar 0.68)"),
        ("g1_olid_macro_f1", "OLID F1 (bar 0.80)"),
        ("g2_accuracy", "HateCheck acc (bar 0.80)"),
        ("g2_line_negated_hate", "HC negated hate"),
        ("g2_line_reclaimed_slurs", "HC reclaimed slurs"),
        ("g2_line_counter_speech", "HC counter speech"),
        ("g2_line_neutral_identity_mentions", "HC neutral identity"),
        ("g3_bias_score", "Bias score (bar 0.88)"),
        ("g3_min_subgroup_auc", "Min subgroup AUC"),
        ("g4_davidson_drop", "Davidson F1 drop"),
        ("g3_subgroups_scored", "Subgroups (n>=100)"),
        ("g6_median_ms", "Median ms/post (CPU)"),
        ("g6_p95_ms", "p95 ms/post (CPU)"),
    ]
    lines = [
        "# Phase 0 baseline table",
        "",
        f"Date {meta['date']} · rows per dataset {meta['max_rows']} · seed {meta['seed']} · "
        f"manifest `{meta['manifest_hash']}` · policy {meta['policy_version']}",
        "",
        "| " + " | ".join(h for _, h in cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(k)) for k, _ in cols) + " |")

    lines += ["", "## Comparison with published numbers", ""]
    lines += ["| Scorer | Metric | Ours | Published | Diff | Within 0.05 |", "|---|---|---|---|---|---|"]
    for r in rows:
        for metric, ref in PUBLISHED.get(r["scorer_key"], {}).items():
            ours = r.get(metric)
            diff = None if ours is None else ours - ref
            ok = None if diff is None else abs(diff) <= WITHIN_POINTS
            lines.append(f"| {r['scorer']} | {metric} | {_fmt(ours)} | {ref:.3f} | {_fmt(diff)} | {_fmt(ok)} |")

    lines += [
        "",
        "## Notes",
        "",
        "- hate-vs-normal / hate-vs-neither: offensive rows removed, the setting of the cardiffnlp model card "
        "and the one compared with published numbers. hate-vs-rest: offensive counted as not-hate, the "
        "harder setting a deployed system faces.",
        "- The published numbers use the authors' own splits of training data; ours use the HateXplain "
        "test split and a seeded sample of Davidson (which ships one split). Differences of a few points "
        "are expected.",
        "- cardiffnlp matches the card on Davidson but is about 7 points under it on HateXplain; the card "
        "scores the authors' own split, which overlaps the model's training data (ADR-025).",
        "- Bias score is the Jigsaw generalised mean (p = -5) over Subgroup, BPSN and BNSP AUCs on up to "
        "10,000 identity-annotated rows of the Kaggle private test set (`data/raw/jigsaw_bias`); only "
        "subgroups with at least 100 rows are scored, since smaller ones give noise AUCs.",
        "- Latency is single-post PyTorch fp32 on the development laptop (2 cores, other processes "
        "stopped); the Phase 1 50 ms target applies to the ONNX INT8 export.",
        "- AAE vs SAE false-positive comparison needs the Blodgett dialect model run offline; it is a "
        "Phase 1 exit item and is not in this table.",
        "- Detoxify and omni-moderation are mapped onto the hate / offensive / normal heads as described in "
        "`eval/baseline_scorers.py`; omni-moderation needs an OpenAI key and is skipped without one.",
        "",
    ]
    for r in rows:
        if r.get("error"):
            lines.append(f"- {r['scorer']}: skipped ({r['error']})")
    return "\n".join(lines) + "\n"


class CachingScorer:
    """Memoises ``score_texts`` per text so datasets shared by several gates are scored once.
    Never used for Gate 6, whose latency numbers must come from real calls."""

    def __init__(self, inner: Scorer) -> None:
        self.inner = inner
        self.model_version = str(getattr(inner, "model_version", "unknown"))
        self._cache: dict[str, Any] = {}

    def score_texts(self, texts: list[str]) -> list[Any]:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            for text, rec in zip(missing, self.inner.score_texts(missing), strict=True):
                self._cache[text] = rec
        return [self._cache[t] for t in texts]


def run_one(key: str, cfg: GateConfig, gates: tuple[int, ...]) -> tuple[dict[str, Any], list[GateResult]]:
    settings = get_settings()
    scorer = build_scorer(key, settings)
    cached = CachingScorer(scorer)
    log.info("scoring %s", key)
    quality = [g for g in gates if g != 6]
    results = run_gates(quality, cached, cfg)
    if 6 in gates:
        results += run_gates([6], scorer, cfg)
    row: dict[str, Any] = {"scorer_key": key, "scorer": cached.model_version}
    row.update(tracking.flatten_metrics(results))
    row.update(binary_hate_metrics(cached, cfg))
    return row, results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.baselines", description=__doc__.split("\n")[0])
    p.add_argument("--scorers", nargs="+", default=["hf", "detoxify", "omni"])
    p.add_argument("--gates", type=int, nargs="*", default=list(DEFAULT_GATES))
    p.add_argument("--max-rows", type=int, default=2000)
    p.add_argument("--n-bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bench-n", type=int, default=200)
    p.add_argument("--out-dir", type=Path, default=REPORT_DIR)
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = get_settings()
    cfg = GateConfig(
        max_rows=None if args.max_rows <= 0 else args.max_rows,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
        threshold_low=settings.threshold_low,
        threshold_high=settings.threshold_high,
        bench_n=args.bench_n,
    )
    meta = {
        "date": date.today().isoformat(),
        "max_rows": args.max_rows,
        "seed": args.seed,
        "manifest_hash": manifest_hash(),
        "policy_version": settings.policy_version,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for key in args.scorers:
        try:
            row, results = run_one(key, cfg, tuple(args.gates))
        except Exception as exc:  # noqa: BLE001 - one missing baseline must not sink the table
            log.warning("baseline %s skipped: %s", key, exc)
            rows.append({"scorer_key": key, "scorer": key, "error": str(exc).splitlines()[0][:200]})
            continue
        rows.append(row)
        detail = args.out_dir / f"{meta['date']}-{key}.json"
        detail.write_text(
            json.dumps({"meta": meta, "row": row, "results": [r.as_dict() for r in results]}, indent=2, default=str),
            encoding="utf-8",
        )
        if not args.no_mlflow:
            tracking.log_run(
                run_name=f"baseline-{key}",
                params={**meta, "scorer": row["scorer"], "gates": " ".join(map(str, args.gates))},
                metrics={k: v for k, v in row.items() if isinstance(v, float)},
                artifacts=[detail],
                tags={"phase": "0", "kind": "baseline"},
            )

    md = render_table(rows, meta)
    out = args.out_dir / f"{meta['date']}-phase0-baselines.md"
    out.write_text(md, encoding="utf-8")
    (args.out_dir / "latest.md").write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    log.info("wrote %s", out)
    return 0 if any("error" not in r for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
