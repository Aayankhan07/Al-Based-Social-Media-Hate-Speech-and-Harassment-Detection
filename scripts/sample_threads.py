"""Draw the annotation sample of reply threads from the de-identified store (docs/05 section 5.3).

Usage::

    python scripts/sample_threads.py --n-threads 1500 --out data/interim/annotation
    python scripts/sample_threads.py --synthetic --n-threads 100 --out <dir>   # dry run, no store needed

Reads every stored moderation result (read-only), rebuilds threads by root, and draws three
strata: A, random per day (40%; the base-rate estimate); B, threads with a reply in the
``escalate`` or ``auto_label`` band (40%); C, threads where one account drew replies from at
least 5 distinct authors in 24 hours or one author replied to the same target on at least 3
days in 30 (20%). Threads need at least 3 replies and are capped at 50 posts.

Writes into ``--out``:

* ``sample_<date>.parquet``: the sampled posts with ``stratum`` and ``sample_weight``;
* ``reply_tasks_<date>.json``: Label Studio import for ``config/label_studio/reply_v1.xml``,
  fast-tier spans as predictions, interleaved by risk;
* ``thread_tasks_<date>.json``: import for ``config/label_studio/thread_v1.xml``;
* ``sample_<date>.summary.json``: eligible and sampled counts per stratum.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # `eval` is a top-level package in the checkout
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--database-url", default=None, help="defaults to HHD_DATABASE_URL / settings")
    p.add_argument("--n-threads", type=int, default=1500, help="1,000 to 2,000 per the data plan")
    p.add_argument("--seed", type=int, default=20270405)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "interim" / "annotation")
    p.add_argument("--synthetic", action="store_true", help="sample from synthetic payloads instead of the store")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from eval import annotation as an
    from hhd.config import get_settings

    settings = get_settings()
    if args.synthetic:
        posts = an.posts_from_results(an.synthetic_store_payloads(n_threads=max(args.n_threads * 2, 50), seed=args.seed))
    else:
        posts = an.load_store_posts(args.database_url or settings.database_url)
    summary = an.thread_summary(posts, settings.pile_on_min_authors, settings.repeat_min_days)
    if summary.empty or not summary["eligible"].any():
        print("no eligible threads (need at least 3 replies); nothing sampled")
        return 1
    sample = an.stratified_sample(summary, n_threads=args.n_threads, seed=args.seed)
    posts_out = an.sampled_posts(posts, sample)
    stamp = date.today().isoformat()
    args.out.mkdir(parents=True, exist_ok=True)
    posts_out.to_parquet(args.out / f"sample_{stamp}.parquet", index=False)
    (args.out / f"reply_tasks_{stamp}.json").write_text(json.dumps(an.reply_tasks(posts_out), indent=1), encoding="utf-8")
    (args.out / f"thread_tasks_{stamp}.json").write_text(json.dumps(an.thread_tasks(posts_out), indent=1), encoding="utf-8")
    report = {
        "threads_in_store": int(len(summary)),
        "eligible": {s: int(summary[f"eligible_{s}"].sum()) for s in ("A", "B", "C")},
        "sampled": {s: int((sample["stratum"] == s).sum()) for s in ("A", "B", "C")},
        "requested": args.n_threads,
        "posts": int(len(posts_out)),
        "truncated_threads": int(posts_out.groupby("thread_id")["truncated"].first().sum()),
        "seed": args.seed,
        "synthetic": bool(args.synthetic),
    }
    (args.out / f"sample_{stamp}.summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if len(sample) < min(1000, args.n_threads):
        print(f"warning: only {len(sample)} threads sampled; the data plan asks for at least 1,000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
