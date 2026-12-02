"""Unattended weekly drift job (docs/07-evaluation-plan.md "Drift suite"; FR-34).

Usage::

    python -m eval.drift_weekly                      # scorer chosen automatically
    python -m eval.drift_weekly --scorer hf --fail-on-alert
    python -m eval.drift_weekly --set-baseline       # make this run the release baseline

Each run re-scores the fixed suite in ``eval/data/drift_suite.jsonl`` (templates, neologism
and coded-term substitutions, benign identity mentions), compares labels with the release
baseline and with the previous run of the same scorer, applies the alert rule (week-over-week
flip rate above 5%, or above 10% against the baseline), and writes:

* ``reports/drift/<date>-<scorer>.md``: the Markdown report;
* ``reports/drift/labels/<scorer>/<date>.json``: this run's labels (next week's "previous");
* ``reports/drift/labels/<scorer>/baseline.json``: created on the first run or with ``--set-baseline``;
* ``reports/drift/latest.json``: a one-line summary for dashboards;

and logs an MLflow run in the ``hhd-drift`` experiment. ``--scorer auto`` picks the fine-tuned
multi-head checkpoint when configured, else the public ``hf`` model when it is in the local
Hugging Face cache, else the ``fake`` scorer (so CI without a model still exercises the job).

Scheduling (weekly, Monday 03:00 local time), from the repository root:

* Windows Task Scheduler::

    schtasks /Create /SC WEEKLY /D MON /ST 03:00 /TN "hhd-drift-weekly" ^
      /TR "cmd /c cd /d \"D:\\path\\to\\repo\" && python -m eval.drift_weekly --unattended >> reports\\drift\\cron.log 2>&1"

* cron::

    0 3 * * 1  cd /path/to/repo && python -m eval.drift_weekly --unattended >> reports/drift/cron.log 2>&1

* GitHub Actions: ``.github/workflows/drift.yml`` (schedule ``0 3 * * 1``, fake scorer when no model).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import re
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from eval import drift

log = logging.getLogger("eval.drift_weekly")

LABELS_DIRNAME = "labels"
EXPERIMENT = "hhd-drift"
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.json$")


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "scorer"


def suite_version(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def hf_model_cached(model_id: str) -> bool:
    """True when the model's config is in the local Hugging Face cache (no network)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(model_id, "config.json")
        return isinstance(hit, str) and Path(hit).exists()
    except Exception:  # noqa: BLE001 - no hub library or unreadable cache means "not cached"
        return False


def choose_scorer(kind: str, settings: Any) -> str:
    if kind != "auto":
        return kind
    if settings.fast_model_dir and Path(settings.fast_model_dir).exists():
        return "multihead"
    if settings.fast_onnx_path and Path(settings.fast_onnx_path).exists():
        return "multihead"
    if hf_model_cached(settings.fast_model_id):
        return "hf"
    return "fake"


def previous_labels(labels_dir: Path, today: str) -> Path | None:
    """Most recent dated labels file strictly before ``today``."""
    if not labels_dir.is_dir():
        return None
    dated = sorted(p for p in labels_dir.iterdir() if _DATE_RE.match(p.name) and p.stem < today)
    return dated[-1] if dated else None


def per_group_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per group: n, accuracy, hateful recall (expected 1) and false-positive rate (expected 0)."""
    rows = []
    for group, g in df.groupby(df["group"].fillna("none"), sort=True):
        pos, neg = g[g["expected"] == 1], g[g["expected"] == 0]
        rows.append(
            {
                "group": group,
                "n": len(g),
                "accuracy": float((g["pred"] == g["expected"]).mean()),
                "hateful_recall": float(pos["pred"].mean()) if len(pos) else float("nan"),
                "benign_fpr": float(neg["pred"].mean()) if len(neg) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def flipped_items(df: pd.DataFrame, reference: dict[str, int], limit: int = 50) -> pd.DataFrame:
    ref = df["id"].map(reference)
    mask = ref.notna() & (ref != df["pred"])
    out = df[mask].assign(reference=ref[mask].astype(int))[["id", "kind", "group", "reference", "pred", "score"]]
    return out.head(limit).reset_index(drop=True)


def render(meta: dict[str, Any], res: drift.DriftResult, flips: pd.DataFrame, groups: pd.DataFrame) -> str:
    from eval.report import _frame_md, fmt

    status = "ALERT" if res.alerts else "OK"
    lines = [
        f"# Drift report {meta['date']}: {res.model_version}",
        "",
        f"- **Status:** {status}",
        f"- **Unattended:** {'yes' if meta['unattended'] else 'no'} ({meta['trigger']})",
        f"- **Scorer:** {meta['scorer']} ({res.model_version}); threshold {meta['threshold']}",
        f"- **Suite:** {meta['suite']} (sha256 {meta['suite_version']}), {res.n} items",
        f"- **Baseline:** {meta['baseline'] or 'none'}{' (created by this run)' if meta['baseline_created'] else ''}",
        f"- **Previous run:** {meta['previous'] or 'none (first run for this scorer)'}",
        f"- **Host:** {meta['host']}; started {meta['started_at']}",
        "",
        "## Flip rates",
        "",
        "| Comparison | Flip rate | Alert above |",
        "|---|---|---|",
        f"| against release baseline | {fmt(res.flip_vs_baseline)} | {drift.BASELINE_FLIP_ALERT:.0%} |",
        f"| week over week | {fmt(res.flip_vs_previous)} | {drift.WEEKLY_FLIP_ALERT:.0%} |",
        "",
    ]
    if res.alerts:
        lines += ["## Alerts", ""] + [f"- {a}" for a in res.alerts] + [
            "",
            "Per the alert rule: open an issue and block any `auto_label` threshold change until this is explained.",
            "",
        ]
    lines += ["## Accuracy by kind", "", "| Kind | Accuracy |", "|---|---|"]
    lines += [f"| {k} | {fmt(v)} |" for k, v in sorted(res.accuracy_by_kind.items())]
    lines += [f"| all | {fmt(res.accuracy)} |", "", "## By protected group", "", _frame_md(groups), ""]
    if len(flips):
        lines += [f"## Items flipped since {meta['flip_reference']} (first {len(flips)})", "", _frame_md(flips), ""]
    lines += [
        "_Covers FR-34. The other FR-33 lines (HateCheck per functionality, subgroup AUCs, escalation, overturn, "
        "cost per 1,000) come from `python -m eval.run`; live escalation and overturn rates need the Phase 3 store._",
    ]
    return "\n".join(lines) + "\n"


def run_weekly(
    scorer: Any,
    scorer_name: str,
    *,
    out_dir: Path = drift.DEFAULT_DRIFT_DIR,
    suite_path: Path = drift.DEFAULT_SUITE_PATH,
    threshold: float = 0.5,
    today: str | None = None,
    set_baseline: bool = False,
    unattended: bool = False,
    trigger: str = "manual",
    mlflow: bool = True,
) -> tuple[drift.DriftResult, Path, dict[str, Any]]:
    """Score the suite, write labels, report and summary; returns (result, report path, meta)."""
    today = today or date.today().isoformat()
    model_slug = slug(str(getattr(scorer, "model_version", scorer_name)))
    labels_dir = out_dir / LABELS_DIRNAME / model_slug
    labels_dir.mkdir(parents=True, exist_ok=True)
    baseline = labels_dir / "baseline.json"
    prev = previous_labels(labels_dir, today)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    res = drift.run(
        scorer,
        suite_path,
        baseline_path=baseline if baseline.exists() and not set_baseline else None,
        previous_path=prev,
        threshold=threshold,
        out_path=labels_dir / f"{today}.json",
    )
    created = False
    if set_baseline or not baseline.exists():
        baseline.write_text(Path(res.labels_path).read_text(encoding="utf-8"), encoding="utf-8")  # type: ignore[arg-type]
        created = True
    df = res.frame if res.frame is not None else pd.DataFrame()
    ref_path = prev or (baseline if not created else None)
    flips = flipped_items(df, drift.load_labels(ref_path)) if ref_path is not None and len(df) else pd.DataFrame()
    meta: dict[str, Any] = {
        "date": today,
        "scorer": scorer_name,
        "model_version": res.model_version,
        "threshold": threshold,
        "suite": Path(suite_path).name,
        "suite_version": suite_version(suite_path),
        "baseline": baseline.relative_to(out_dir).as_posix() if baseline.exists() else None,
        "baseline_created": created,
        "previous": prev.relative_to(out_dir).as_posix() if prev else None,
        "flip_reference": "previous run" if prev else "baseline",
        "unattended": unattended,
        "trigger": trigger,
        "host": f"{platform.system()} {platform.release()} / Python {platform.python_version()}",
        "started_at": started,
    }
    md_path = out_dir / f"{today}-{model_slug}.md"
    md_path.write_text(render(meta, res, flips, per_group_table(df) if len(df) else pd.DataFrame()), encoding="utf-8")
    summary = {**meta, **res.as_dict(), "report": md_path.name}
    (out_dir / "latest.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if mlflow:
        from eval import tracking

        metrics = {"accuracy": res.accuracy, "n": float(res.n), "alerts": float(len(res.alerts))}
        metrics.update({f"accuracy_{k}": v for k, v in res.accuracy_by_kind.items()})
        if res.flip_vs_baseline is not None:
            metrics["flip_vs_baseline"] = res.flip_vs_baseline
        if res.flip_vs_previous is not None:
            metrics["flip_vs_previous"] = res.flip_vs_previous
        run_id = tracking.log_run(
            run_name=f"drift-{model_slug}-{today}",
            params={k: v for k, v in meta.items() if k not in ("started_at",)},
            metrics=metrics,
            artifacts=[md_path, labels_dir / f"{today}.json"],
            experiment=EXPERIMENT,
            tags={"job": "drift_weekly", "unattended": str(unattended).lower()},
        )
        meta["mlflow_run_id"] = run_id
    return res, md_path, meta


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m eval.drift_weekly", description="Weekly drift job.")
    p.add_argument("--scorer", default="auto", help="auto | fake | hf | multihead | detoxify")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--suite", type=Path, default=drift.DEFAULT_SUITE_PATH)
    p.add_argument("--out-dir", type=Path, default=drift.DEFAULT_DRIFT_DIR)
    p.add_argument("--set-baseline", action="store_true", help="store this run as the release baseline")
    p.add_argument("--unattended", action="store_true", help="mark the run as scheduled (also set by CI=true)")
    p.add_argument("--fail-on-alert", action="store_true", help="exit 3 when an alert fires")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from eval.run import build_scorer
    from hhd.config import get_settings

    settings = get_settings()
    name = choose_scorer(args.scorer, settings)
    if name in ("hf", "multihead", "detoxify"):
        try:
            import torch

            torch.set_num_threads(args.threads)
        except ImportError:
            pass
    scorer = build_scorer(name, settings)
    in_ci = os.environ.get("CI", "").lower() == "true"
    trigger = os.environ.get("GITHUB_EVENT_NAME") or ("scheduler" if args.unattended else "manual")
    res, md_path, meta = run_weekly(
        scorer,
        name,
        out_dir=args.out_dir,
        suite_path=args.suite,
        threshold=args.threshold,
        set_baseline=args.set_baseline,
        unattended=args.unattended or in_ci,
        trigger=trigger,
        mlflow=not args.no_mlflow,
    )
    sys.stdout.write(md_path.read_text(encoding="utf-8"))
    log.info("wrote %s", md_path)
    for alert in res.alerts:
        log.warning("drift alert: %s", alert)
    return 3 if (res.alerts and args.fail_on_alert) else 0


if __name__ == "__main__":
    raise SystemExit(main())
