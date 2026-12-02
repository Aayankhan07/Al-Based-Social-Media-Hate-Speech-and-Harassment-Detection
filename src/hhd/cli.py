"""``hhd`` command line: api | score | jetstream | discord | seed | eval."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import Sequence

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
    from hhd.ingest.discord_bot import api_handler
    from hhd.ingest.jetstream import run_jetstream

    settings = get_settings()
    handler = api_handler(settings)
    try:
        asyncio.run(run_jetstream(settings, handler, args.cursor))
    except KeyboardInterrupt:
        pass
    return 0


def _cmd_discord(args: argparse.Namespace) -> int:
    from hhd.ingest.discord_bot import run_discord

    run_discord(get_settings())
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

    p_js = sub.add_parser("jetstream", help="tail Bluesky Jetstream and POST posts to /moderate")
    p_js.add_argument("--cursor", default=None, help="cursor checkpoint file (default from settings)")
    p_js.set_defaults(func=_cmd_jetstream)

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
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
