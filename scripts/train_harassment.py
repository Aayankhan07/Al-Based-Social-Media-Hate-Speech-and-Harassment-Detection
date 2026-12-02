"""Train and evaluate the gradient-boosted harassment model on ConvoKit CGA-CMV (Gate 5).

Usage::

    python scripts/train_harassment.py --scorer fake
    python scripts/train_harassment.py --scorer hf --max-conversations 1500 --threads 4

Per-utterance scores come from any ``eval.run`` scorer and are cached under
``data/interim/harassment_scores/`` so a CPU run is never repeated. The script

* fits the thread-view model (``models/harassment/gbm_thread.joblib``) and the flagged-event
  view used by the runtime aggregator (``models/harassment/gbm.joblib``) on the train split,
  chooses thresholds on val at the realistic prevalence, and scores test once;
* writes ``reports/harassment/<date>-<scorer>.md`` and ``.json`` with rules, per-post and GBM
  rows at the published and realistic prevalences, each with bootstrap intervals;
* optionally adds the own-corpus block (``--own-corpus`` parquet, or ``--synthetic-own`` for
  the synthetic stand-in) and logs everything to MLflow.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # `eval` is a top-level package in the checkout, not installed
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "harassment"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scorer", default="fake", help="eval.run scorer: fake | hf | multihead | detoxify")
    p.add_argument("--max-conversations", type=int, default=None, help="seeded, stratified cap (default all 6,842)")
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flag-threshold", type=float, default=0.5, help="risk at which a post counts as flagged")
    p.add_argument("--realistic-prevalence", type=float, default=None, help="override the assumed 5%%")
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads for model scorers")
    p.add_argument("--own-corpus", type=str, default=None, help="own-corpus parquet (thread-level block)")
    p.add_argument("--synthetic-own", action="store_true", help="add the synthetic own-corpus stand-in block")
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    p.add_argument("--no-save", action="store_true", help="do not write model files")
    p.add_argument("--no-mlflow", action="store_true")
    return p


def render(meta: dict, table, importance, n_conv: dict, passes: dict) -> str:
    from eval.report import _frame_md

    lines = [
        f"# Harassment layer: Gate 5 on CGA-CMV ({meta['scorer']})",
        "",
        f"- **Date:** {meta['date']}",
        f"- **Scorer:** {meta['scorer']} (per-utterance fast-tier scores)",
        f"- **Conversations:** train {n_conv.get('train')}, val {n_conv.get('val')}, test {n_conv.get('test')}"
        f" (cap {meta['max_conversations'] or 'none'}, seed {meta['seed']})",
        f"- **Flag threshold:** risk >= {meta['flag_threshold']}",
        f"- **Prevalence:** CGA-CMV is 0.5 by construction; realistic rows reweight negatives to "
        f"{meta['realistic_prevalence']} (assumed thread-level rate; sensitivity at {meta['low_prevalence']}).",
        "- **Task:** forecast derailment from the conversation prefix (final comment removed), "
        "fit on train, thresholds on val, test scored once.",
        "",
        "## Results (test split; 95% stratified bootstrap intervals)",
        "",
        _frame_md(table),
        "",
        "## Pass rule",
        "",
        "Aggregator PR-AUC interval entirely above the per-post-only interval:",
        "",
    ]
    for k, v in passes.items():
        lines.append(f"- {k}: {'n/a' if v is None else ('yes' if v else 'no')}")
    if importance is not None and len(importance):
        lines += ["", "## Permutation importance (GBM, test, average precision)", "", _frame_md(importance, digits=4)]
    lines += [
        "",
        "_`rules` replays pile_on / repeat_targeting through HarassmentAggregator over flagged posts; "
        "`per_post` is the maximum risk in the prefix; `gbm_flagged_view` sees only flagged posts without "
        "scores, as the runtime aggregator does._",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    try:
        import torch

        torch.set_num_threads(args.threads)
    except ImportError:
        pass

    import pandas as pd

    from eval import harassment, own_corpus
    from eval.run import build_scorer
    from hhd.config import get_settings

    settings = get_settings()
    scorer = build_scorer(args.scorer, settings)
    realistic = args.realistic_prevalence or harassment.REALISTIC_PREVALENCE
    prevalences = (None, realistic, harassment.LOW_PREVALENCE)
    res = harassment.run_cga(
        scorer,
        settings,
        max_conversations=args.max_conversations,
        prevalences=prevalences,
        flag_threshold=args.flag_threshold,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    table = res.table
    if args.own_corpus or args.synthetic_own:
        posts = pd.read_parquet(args.own_corpus) if args.own_corpus else own_corpus.make_synthetic_corpus(seed=args.seed)
        own = harassment.run_own_corpus(
            scorer, settings, posts, prevalences=(None,), flag_threshold=args.flag_threshold,
            n_bootstrap=args.n_bootstrap, seed=args.seed,
        )
        if not args.own_corpus:
            own["dataset"] = own["dataset"].str.replace("own_corpus", "own_synthetic", regex=False)
        table = pd.concat([table, own], ignore_index=True)

    rk = f"{realistic:g}"
    passes = {
        f"gbm vs per_post at {rk}": harassment.beats_per_post(table, "cga_cmv", rk, "gbm"),
        f"rules vs per_post at {rk}": harassment.beats_per_post(table, "cga_cmv", rk, "rules"),
    }
    model_version = str(getattr(scorer, "model_version", args.scorer))
    meta = {
        "date": date.today().isoformat(),
        "scorer": model_version,
        "max_conversations": args.max_conversations,
        "seed": args.seed,
        "flag_threshold": args.flag_threshold,
        "realistic_prevalence": realistic,
        "low_prevalence": harassment.LOW_PREVALENCE,
        "n_conversations": res.n_conversations,
    }
    out_dir = args.report_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{meta['date']}-{harassment._safe(model_version)}"
    md_path = out_dir / f"{stem}.md"
    md_path.write_text(render(meta, table, res.feature_importance, res.n_conversations, passes), encoding="utf-8")
    (out_dir / f"{stem}.json").write_text(
        json.dumps({"meta": meta, "passes": passes, "table": table.to_dict(orient="records")}, indent=2, default=str),
        encoding="utf-8",
    )
    print(md_path.read_text(encoding="utf-8"))

    if not args.no_save:
        model_dir = args.model_dir or harassment.MODEL_DIR
        res.model.meta.update(meta)
        res.runtime_model.meta.update(meta)
        res.model.save(model_dir / "gbm_thread.joblib")
        res.runtime_model.save(model_dir / "gbm.joblib")
        print(f"saved {model_dir / 'gbm_thread.joblib'} and {model_dir / 'gbm.joblib'}")

    if not args.no_mlflow:
        from eval import tracking

        metrics = {}
        for row in table.to_dict(orient="records"):
            key = f"{row['dataset']}_{row['system']}_{str(row['prevalence']).replace(' ', '_')}"
            for m in ("positive_f1", "pr_auc"):
                metrics[f"{key}_{m}"] = row[m]
        tracking.log_run(
            run_name=f"harassment-{args.scorer}",
            params={**{k: v for k, v in meta.items() if k != "n_conversations"}, **res.n_conversations},
            metrics={k.replace("(", "").replace(")", "").replace(".", "p"): v for k, v in metrics.items()},
            artifacts=[md_path],
            tags={"gate": "5"},
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
