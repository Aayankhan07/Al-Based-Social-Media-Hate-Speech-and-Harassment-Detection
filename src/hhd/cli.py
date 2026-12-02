"""``hhd`` command line: api | score | ingest | jetstream | discord | audit | retention | training | seed | eval."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import Sequence
from typing import Any

from hhd.config import get_settings

INSECURE_TOKENS = frozenset({"", "dev-token", "changeme"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _cmd_api(args: argparse.Namespace) -> int:
    import uvicorn

    token = get_settings().api_token
    if args.host not in LOOPBACK_HOSTS and token in INSECURE_TOKENS:
        print(
            f"refusing to bind {args.host} with the default API token; "
            "set HHD_API_TOKEN to a long random value (e.g. python -c \"import secrets; print(secrets.token_urlsafe(32))\")",
            file=sys.stderr,
        )
        return 2
    uvicorn.run("hhd.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.fake:
        from hhd.testing import FakeScorer

        scorer = FakeScorer()
    else:
        from hhd.models.fast_tier import get_scorer

        scorer = get_scorer(settings)
    for record in scorer.score_texts(list(args.text)):
        print(json.dumps(record.model_dump(mode="json"), indent=2))
    return 0


def _cmd_jetstream(args: argparse.Namespace) -> int:
    """Live Jetstream tail. Refuses to start until the ethics gate is open."""
    from hhd.ingest import runner
    from hhd.ingest.jetstream import live_ingest_problems

    settings = get_settings()
    problems = live_ingest_problems(settings)
    if problems:
        print("live ingest refused:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        print("Replay recorded traffic instead: hhd ingest replay <file.jsonl>", file=sys.stderr)
        return 3
    try:
        asyncio.run(runner.live(settings, via_api=getattr(args, "via_api", False), cursor_path=args.cursor))
    except KeyboardInterrupt:
        pass
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    """Feed a recorded Jetstream JSONL file through the live code path (no ethics gate needed)."""
    from hhd.ingest import runner

    settings = get_settings()
    if args.db:
        settings = settings.model_copy(update={"database_url": args.db})
    summary = asyncio.run(
        runner.replay(settings, args.file, via_api=args.via_api, cursor_path=args.cursor, real_model=args.real_model)
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _cmd_discord(args: argparse.Namespace) -> int:
    from hhd.ingest.discord_bot import run_discord
    from hhd.ingest.jetstream import live_ingest_problems

    settings = get_settings()
    problems = live_ingest_problems(settings)
    if problems:
        print("discord bot refused:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        return 3
    run_discord(settings)
    return 0


def _repo(db: str | None) -> Any:
    from hhd.storage.db import init_db
    from hhd.storage.repo import Repo

    return Repo(init_db(db or get_settings().database_url))


def _parse_ts(value: str | None) -> Any:
    from datetime import UTC, datetime

    if not value:
        return None
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _cmd_audit_export(args: argparse.Namespace) -> int:
    from pathlib import Path

    from hhd.audit_export import to_csv, to_jsonl

    repo = _repo(args.db)
    records = repo.iter_audit(since=_parse_ts(args.since), until=_parse_ts(args.until))
    chunks = to_csv(records) if args.format == "csv" else to_jsonl(records)
    if args.out == "-":
        for chunk in chunks:
            sys.stdout.write(chunk)
        return 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        for chunk in chunks:
            fh.write(chunk)
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


def _cmd_audit_validate(args: argparse.Namespace) -> int:
    from pathlib import Path

    from hhd.audit_export import parse_csv, parse_jsonl, validate_records, verify_chain

    text = Path(args.file).read_text(encoding="utf-8")
    is_csv = args.file.lower().endswith(".csv")
    rows = parse_csv(text) if is_csv else parse_jsonl(text)
    summary = validate_records(rows)
    chain_ok: bool | None = None
    checked, bad = 0, None
    if rows and not is_csv:
        chain_ok, checked, bad = verify_chain(rows)
    summary["chain"] = {"ok": chain_ok, "checked": checked, "first_bad": bad}
    summary["invalid"] = summary["invalid"][:20]
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] and chain_ok is not False else 1


def _cmd_retention(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from hhd.schemas import utcnow

    settings = get_settings()
    days = args.days if args.days is not None else settings.retention_days
    cutoff = utcnow() - timedelta(days=days)
    counts = _repo(args.db).purge_before(cutoff)
    print(json.dumps({"cutoff": cutoff.isoformat(), "days": days, "removed": counts}, indent=2))
    return 0


def _cmd_training_export(args: argparse.Namespace) -> int:
    """Write reviewer and appeal labels from the training store as JSONL (FR-31)."""
    import hashlib
    from pathlib import Path

    repo = _repo(args.db)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n, offset = 0, 0
    with out.open("w", encoding="utf-8") as fh:
        while True:
            rows = repo.training_rows(limit=1000, offset=offset)
            if not rows:
                break
            for row in rows:
                fh.write(json.dumps(row, default=str, sort_keys=True) + "\n")
                n += 1
            offset += len(rows)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(json.dumps({"path": str(out), "rows": n, "sha256": digest}, indent=2))
    return 0


def _cmd_seed(args: argparse.Namespace) -> int:
    import runpy

    from hhd.config import REPO_ROOT

    script = REPO_ROOT / "scripts" / "seed_demo.py"
    if not script.exists():
        print(f"seed script not found: {script}", file=sys.stderr)
        return 1
    sys.argv = [str(script), *args.rest]
    runpy.run_path(str(script), run_name="__main__")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from eval.run import main as eval_main

    argv: list[str] = []
    if args.gate:
        argv += ["--gates", *[str(g) for g in args.gate]]
    argv += list(args.rest)
    result = eval_main(argv)
    return int(result or 0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hhd", description="Hate speech and harassment moderation cascade.")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_api = sub.add_parser("api", help="run the FastAPI service with uvicorn")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8000)
    p_api.add_argument("--reload", action="store_true")
    p_api.set_defaults(func=_cmd_api)

    p_score = sub.add_parser("score", help="score one or more texts with the fast tier")
    p_score.add_argument("text", nargs="+")
    p_score.add_argument("--fake", action="store_true", help="use the marker-driven FakeScorer")
    p_score.set_defaults(func=_cmd_score)

    p_js = sub.add_parser("jetstream", help="tail live Bluesky Jetstream (needs HHD_LIVE_INGEST_APPROVED)")
    p_js.add_argument("--cursor", default=None, help="cursor checkpoint file (default from settings)")
    p_js.add_argument("--via-api", action="store_true", help="send posts to a running API instead of in-process")
    p_js.set_defaults(func=_cmd_jetstream)

    p_ing = sub.add_parser("ingest", help="ingest: live Jetstream or replay of recorded events")
    ing = p_ing.add_subparsers(dest="ingest_command", required=True)
    p_live = ing.add_parser("jetstream", help="tail live Jetstream (needs HHD_LIVE_INGEST_APPROVED)")
    p_live.add_argument("--cursor", default=None)
    p_live.add_argument("--via-api", action="store_true")
    p_live.set_defaults(func=_cmd_jetstream)
    p_rep = ing.add_parser("replay", help="feed a recorded Jetstream JSONL file through the live code path")
    p_rep.add_argument("file")
    p_rep.add_argument("--db", default=None, help="database URL (default HHD_DATABASE_URL)")
    p_rep.add_argument("--via-api", action="store_true", help="POST to a running API's /v1/ingest")
    p_rep.add_argument("--real-model", action="store_true", help="use the configured fast tier, not FakeScorer")
    p_rep.add_argument("--cursor", default=None, help="optional cursor file for the replay (never the live one)")
    p_rep.set_defaults(func=_cmd_replay)

    p_audit = sub.add_parser("audit", help="export or validate the Article 17 audit log")
    aud = p_audit.add_subparsers(dest="audit_command", required=True)
    p_exp = aud.add_parser("export", help="export audit records as JSONL or CSV")
    p_exp.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    p_exp.add_argument("--since", default=None, help="ISO 8601, inclusive")
    p_exp.add_argument("--until", default=None, help="ISO 8601, exclusive")
    p_exp.add_argument("--out", default="-", help="output file, or - for stdout")
    p_exp.add_argument("--db", default=None)
    p_exp.set_defaults(func=_cmd_audit_export)
    p_val = aud.add_parser("validate", help="check an export for every Article 17 field and the hash chain")
    p_val.add_argument("file")
    p_val.set_defaults(func=_cmd_audit_validate)

    p_ret = sub.add_parser("retention", help="purge post text older than the retention window")
    p_ret.add_argument("--days", type=int, default=None, help="default HHD_RETENTION_DAYS (90)")
    p_ret.add_argument("--db", default=None)
    p_ret.set_defaults(func=_cmd_retention)

    p_tr = sub.add_parser("training", help="training-store utilities")
    tr = p_tr.add_subparsers(dest="training_command", required=True)
    p_tex = tr.add_parser("export", help="write reviewer/appeal labels as JSONL with a checksum")
    p_tex.add_argument("--out", default="data/processed/reviewer_feedback.jsonl")
    p_tex.add_argument("--db", default=None)
    p_tex.set_defaults(func=_cmd_training_export)

    p_dc = sub.add_parser("discord", help="run the Discord listener bot")
    p_dc.set_defaults(func=_cmd_discord)

    p_seed = sub.add_parser("seed", help="seed demo data through the pipeline")
    p_seed.add_argument("rest", nargs=argparse.REMAINDER)
    p_seed.set_defaults(func=_cmd_seed)

    p_eval = sub.add_parser("eval", help="run evaluation gates (delegates to eval.run)")
    p_eval.add_argument("--gate", type=int, action="append", help="gate number; repeatable")
    p_eval.add_argument("rest", nargs=argparse.REMAINDER)
    p_eval.set_defaults(func=_cmd_eval)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
