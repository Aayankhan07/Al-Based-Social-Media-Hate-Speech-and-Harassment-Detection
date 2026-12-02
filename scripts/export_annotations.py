"""Turn Label Studio JSON exports into the own-corpus parquet with soft labels (docs/09).

Usage::

    python scripts/export_annotations.py --export reply_export.json thread_export.json \
        --sample data/interim/annotation/sample_2027-04-05.parquet \
        --out data/processed/own_corpus.parquet

Every annotator's record is kept in the ``annotations`` column; soft labels are the mean over
annotators and hard labels the majority (``undecided`` when all three differ on hate3), so
disagreement is preserved, never reconciled. Annotator identities are pseudonymised.
Krippendorff's alpha per head is written next to the parquet as ``<out>.agreement.csv`` and
printed against the section 8 targets. ``--synthetic`` runs the whole path on synthetic data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # `eval` is a top-level package in the checkout
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", type=Path, nargs="*", default=[], help="Label Studio JSON export file(s)")
    p.add_argument("--sample", type=Path, default=None, help="sample parquet from sample_threads.py (adds root posts)")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "processed" / "own_corpus.parquet")
    p.add_argument("--synthetic", action="store_true", help="use a synthetic export instead of --export")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import pandas as pd

    from eval import annotation as an
    from eval import own_corpus

    if args.synthetic:
        tasks = an.synthetic_export(own_corpus.make_synthetic_corpus(n_threads=120, seed=args.seed), seed=args.seed)
    else:
        if not args.export:
            print("give --export <file.json> (or --synthetic)")
            return 2
        tasks = []
        for path in args.export:
            data = json.loads(path.read_text(encoding="utf-8"))
            tasks.extend(data if isinstance(data, list) else data.get("tasks", []))
    roots = None
    if args.sample is not None:
        sample = pd.read_parquet(args.sample)
        roots = sample[sample["parent_id"].isna()]
    corpus = an.build_corpus(tasks, roots=roots)
    replies, threads = an.parse_export(tasks)
    agreement = an.agreement_table(replies, threads)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(args.out, index=False)
    agreement.to_csv(args.out.with_suffix(".agreement.csv"), index=False)
    problems = own_corpus.validate(corpus)
    print(f"wrote {args.out}: {len(corpus)} posts, {corpus['thread_id'].nunique() if len(corpus) else 0} threads")
    print(agreement.to_string(index=False))
    if "n_problems" in corpus.columns and corpus["n_problems"].sum():
        print(f"{int(corpus['n_problems'].sum())} tool-check problems across annotations (see the annotations column)")
    for p in problems:
        print(f"check: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
