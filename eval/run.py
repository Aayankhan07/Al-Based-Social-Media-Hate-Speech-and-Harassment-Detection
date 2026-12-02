"""Command line entry point for the evaluation harness.

Examples::

    python -m eval.run --gates 1 2 --scorer fake --max-rows 200
    python -m eval.run --gates 1 2 3 4 5 6 --scorer hf --max-rows 2000 --adversarial --drift
    python -m eval.run --scorer multihead --own-corpus data/processed/own_corpus.parquet
    python -m eval.run --gates 2 --scorer fake --cascade --reasoner-provider stub --max-rows 300

``--scorer fake`` uses the marker-driven ``hhd.testing.FakeScorer`` (no model download),
``hf`` the public ``cardiffnlp`` checkpoint from settings, and ``multihead`` the fine-tuned
checkpoint or ONNX file configured through ``HHD_FAST_MODEL_DIR`` / ``HHD_FAST_ONNX_PATH``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any

from eval import adversarial, datasets, drift, report
from eval.gates import GateConfig, run_gates
from hhd.config import REPO_ROOT, Settings, get_settings
from hhd.schemas import Scorer

log = logging.getLogger("eval.run")

SCORERS = ("fake", "hf", "multihead", "detoxify", "omni")


def build_scorer(kind: str, settings: Settings) -> Scorer:
    if kind == "fake":
        from hhd.testing import FakeScorer

        return FakeScorer()
    if kind == "detoxify":
        from eval.baseline_scorers import DetoxifyScorer

        return DetoxifyScorer(max_length=settings.fast_max_length, device=settings.fast_device)
    if kind == "omni":
        from eval.baseline_scorers import OmniModerationScorer

        return OmniModerationScorer(api_key=settings.openai_api_key)
    if kind == "hf":
        from hhd.models.fast_tier import HFHateScorer

        return HFHateScorer(settings.fast_model_id, max_length=settings.fast_max_length, device=settings.fast_device)
    if kind == "multihead":
        from hhd.models.fast_tier import MultiHeadScorer

        if not (settings.fast_model_dir or settings.fast_onnx_path):
            raise SystemExit("--scorer multihead needs HHD_FAST_MODEL_DIR or HHD_FAST_ONNX_PATH")
        return MultiHeadScorer(
            model_dir=settings.fast_model_dir,
            onnx_path=settings.fast_onnx_path,
            max_length=settings.fast_max_length,
            device=settings.fast_device,
        )
    raise SystemExit(f"unknown scorer {kind!r}; choose from {', '.join(SCORERS)}")


def build_cascade_scorer(
    encoder: Scorer,
    settings: Settings,
    provider: str | None,
    model: str | None,
    cache_only: bool = False,
    cache_dir: str | Path | None = None,
) -> Scorer:
    """Encoder plus the cached Policy reasoner on the escalation band (``eval.cascade.CascadeScorer``)."""
    from eval.cascade import CascadeScorer
    from eval.llm_cache import DEFAULT_CACHE_DIR, CachedReasoner, build_reasoner
    from hhd.router import Router

    cached = CachedReasoner(
        build_reasoner(settings, provider=provider, model=model),
        cache_dir=cache_dir or DEFAULT_CACHE_DIR,
        cache_only=cache_only,
    )
    return CascadeScorer(encoder, cached, Router(settings))


def manifest_hash(path: Path = REPO_ROOT / "data" / "manifest.json") -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def thresholds_version(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m eval.run", description="Run the release gates.")
    p.add_argument("--gates", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6], help="gate numbers (default all)")
    p.add_argument("--scorer", choices=SCORERS, default="fake")
    p.add_argument("--max-rows", type=int, default=2000, help="rows per dataset (0 = all)")
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--own-corpus", type=str, default=None, help="parquet with text and label/toxic (Gate 5)")
    p.add_argument("--civil-data-dir", type=str, default=None, help="Kaggle jigsaw-unintended-bias files (Gate 3)")
    p.add_argument("--include-cga", action="store_true", help="load ConvoKit CGA-CMV in Gate 5")
    p.add_argument("--bench-n", type=int, default=200)
    p.add_argument("--out-dir", type=str, default=str(report.DEFAULT_REPORT_DIR))
    p.add_argument("--adversarial", action="store_true", help="also run the adversarial suite on HateCheck hateful cases")
    p.add_argument("--drift", action="store_true", help="also score the drift suite")
    p.add_argument("--drift-suite", type=str, default=str(drift.DEFAULT_SUITE_PATH))
    p.add_argument("--drift-baseline", type=str, default=None, help="release baseline labels JSON")
    p.add_argument("--drift-previous", type=str, default=None, help="previous week's labels JSON")
    p.add_argument("--json", action="store_true", help="print the results as JSON to stdout")
    p.add_argument("--no-mlflow", action="store_true", help="do not log this run to MLflow (mlruns/)")
    p.add_argument(
        "--cascade",
        action="store_true",
        help="wrap the scorer in the cascade: the Policy reasoner decides posts in the escalation band (Phase 2)",
    )
    p.add_argument("--reasoner-provider", default=None, help="with --cascade: stub | groq | anthropic | openai | local")
    p.add_argument("--reasoner-model", default=None, help="with --cascade: model id (default from settings)")
    p.add_argument("--reasoner-cache-only", action="store_true", help="with --cascade: use cached reasoner answers only")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    scorer = build_scorer(args.scorer, settings)
    if args.cascade:
        scorer = build_cascade_scorer(scorer, settings, args.reasoner_provider, args.reasoner_model, args.reasoner_cache_only)
    cfg = GateConfig(
        max_rows=None if args.max_rows <= 0 else args.max_rows,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
        threshold=args.threshold,
        threshold_low=settings.threshold_low,
        threshold_high=settings.threshold_high,
        own_corpus_path=args.own_corpus,
        civil_data_dir=args.civil_data_dir,
        include_cga=args.include_cga,
        bench_n=args.bench_n,
    )
    results = run_gates(args.gates, scorer, cfg)
    model_version = str(getattr(scorer, "model_version", settings.model_version))
    meta: dict[str, Any] = {
        "model_version": model_version,
        "policy_version": settings.policy_version,
        "thresholds_version": thresholds_version(Path(settings.thresholds_path)),
        "manifest_hash": manifest_hash(),
        "seed": args.seed,
        "date": date.today().isoformat(),
        "scorer": args.scorer,
        "max_rows": args.max_rows,
        "cascade": bool(args.cascade),
    }
    if args.cascade:
        meta["escalation_rate"] = getattr(scorer, "escalation_rate", None)
        meta["reasoner_missing"] = getattr(scorer, "llm_missing", None)
    out_dir = Path(args.out_dir)
    md_path = report.write_report(results, meta, out_dir)
    log.info("wrote %s", md_path)

    extra: dict[str, Any] = {}
    if args.adversarial:
        hc = datasets.load_hatecheck(max_rows=cfg.max_rows)
        hateful = hc[hc["label"] == 1]["text"].astype(str).tolist()
        table = adversarial.run(scorer, hateful, threshold=args.threshold, seed=args.seed)
        extra["adversarial"] = {"table": table.to_dict(orient="records"), **adversarial.summary(table)}
        adv_path = md_path.with_name(md_path.stem + "-adversarial.md")
        adv_path.write_text("# Adversarial suite\n\n" + table.to_markdown(index=False) + "\n", encoding="utf-8")
        log.info("wrote %s", adv_path)
    if args.drift:
        drift_out = drift.DEFAULT_DRIFT_DIR / f"{meta['date']}-{model_version.replace('/', '_')}.json"
        res = drift.run(
            scorer,
            args.drift_suite,
            baseline_path=args.drift_baseline,
            previous_path=args.drift_previous,
            threshold=args.threshold,
            out_path=drift_out,
        )
        extra["drift"] = res.as_dict()
        for alert in res.alerts:
            log.warning("drift alert: %s", alert)

    if not args.no_mlflow and args.scorer != "fake":
        from eval import tracking

        run_id = tracking.log_run(
            run_name=f"{'cascade-' if args.cascade else ''}{args.scorer}-gates{''.join(map(str, args.gates))}",
            params={**meta, "gates": " ".join(map(str, args.gates)), "threshold": args.threshold},
            metrics=tracking.flatten_metrics(results),
            artifacts=[md_path],
        )
        if run_id:
            log.info("mlflow run %s", run_id)

    if args.json:
        payload = {"meta": meta, "results": [r.as_dict() for r in results], **extra}
        json.dump(payload, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(md_path.read_text(encoding="utf-8"))
        for key, val in extra.items():
            sys.stdout.write(f"\n## {key}\n\n{json.dumps(val, indent=2, default=str)}\n")

    gated = [r.passed for r in results if r.passed is not None]
    drift_ok = extra.get("drift", {}).get("passed", True)
    return 0 if all(gated) and drift_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
