"""Offline drill: one full day of flagged traffic through the whole Phase 3 path.

    python scripts/replay_day.py                    # ~3,000 synthetic posts over 24 hours
    python scripts/replay_day.py --posts 500        # quicker run

Steps, all in-process and offline (no network, no accounts):

1. Generate a day of synthetic Jetstream traffic (scripts/make_jetstream_fixture.py)
   and replay it through ``jetstream.consume`` -> ``IngestService`` -> pipeline,
   exactly the path the live consumer uses.
2. Clear the review queue through the real API routes (``/v1/queue``,
   ``/v1/reviews``) with simulated reviewers who follow the policy markers.
3. File appeals on labels nobody reviewed and resolve them through
   ``/v1/appeals`` with a different reviewer (overturned labels are negated and
   written back to the training store).
4. Run Discord decisions through the sink in dry-run mode.
5. Export the audit log through ``/v1/audit/export`` (JSONL and CSV), validate
   every Article 17 field and the hash chain, and replay the day a second time to
   show nothing is decided twice.

Prints queue throughput and a pass/fail line per check, writes
``data/drill/report.json``, and exits 1 if any check fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sqlite3
import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from make_jetstream_fixture import DEFAULT_START, generate, write  # noqa: E402

from hhd.config import Settings  # noqa: E402

TOKEN = "drill-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
REVIEWERS = ("m_01", "m_02", "m_03")
EXCEPTION_MARKERS = ("[counter]", "[reclaimed]", "[quote]")
CONTENT_MARKERS = {"[threat]": "R2", "[hate]": "H2", "[identity]": "R4", "[sexual]": "R3", "[insult]": "R1"}
SECONDS_PER_ITEM = 15.0  # assumed human handling time per queue item, for staffing estimates


def oracle(item: dict[str, Any]) -> dict[str, Any]:
    """Simulated reviewer: follows the policy using the placeholder markers."""
    text = item["post"]["text"].lower()
    sys_dec = item["system_decision"]
    if any(m in text for m in EXCEPTION_MARKERS):
        return {"action": "none", "category": "none", "target": [], "severity": 0, "policy_clause": "E1", "confidence": 1.0}
    for marker, clause in CONTENT_MARKERS.items():
        if marker in text:
            if sys_dec["action"] != "none":
                return dict(sys_dec, confidence=1.0)
            category = "hate" if clause.startswith("H") else "harassment"
            return {
                "action": "warn",
                "category": category,
                "target": sys_dec.get("target", []),
                "severity": max(2, sys_dec.get("severity", 0)),
                "policy_clause": sys_dec["policy_clause"] if sys_dec["policy_clause"] not in ("none", "") else clause,
                "confidence": 1.0,
            }
    return {"action": "none", "category": "none", "target": [], "severity": 0, "policy_clause": "none", "confidence": 1.0}


def run(posts: int, hours: float, seed: int, out_dir: Path, appeals: int) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    from hhd.actions.discord_actions import DiscordSink
    from hhd.api import deps
    from hhd.api.app import create_app
    from hhd.audit_export import parse_csv, parse_jsonl, validate_records, verify_chain
    from hhd.ingest import runner
    from hhd.ingest.jetstream import live_ingest_problems
    from hhd.ingest.service import IngestService
    from hhd.schemas import PostRecord

    out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / "drill.db"
    for p in out_dir.glob("drill.db*"):
        p.unlink()
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db.as_posix()}",
        api_token=TOKEN,
        reasoner_provider="stub",
        pseudonym_salt="drill-only-salt",
        labeler_token=None,
        appeal_url="https://dashboard.example.test/appeals",
    )

    # 1. ingest ------------------------------------------------------------------
    start = DEFAULT_START
    events = generate(posts, seed, start, hours)
    day_file = out_dir / "day.jsonl"
    write(events, day_file)
    pipeline, repo, labeler = runner.build_offline_pipeline(settings)
    service = IngestService(pipeline, repo, settings.dedupe_window_hours)
    t0 = time.perf_counter()
    ingest_summary = asyncio.run(runner.replay(settings, day_file, service=service))
    ingest_s = time.perf_counter() - t0
    frames = ingest_summary["frames"]

    app = create_app()
    app.dependency_overrides[deps.get_settings] = lambda: settings
    app.dependency_overrides[deps.get_repo] = lambda: repo
    app.dependency_overrides[deps.get_pipeline] = lambda: pipeline
    app.dependency_overrides[deps.get_labeler] = lambda: labeler
    app.dependency_overrides[deps.get_ingest_service] = lambda: service
    client = TestClient(app)

    # 2. clear the queue ------------------------------------------------------------
    depth_start = repo.stats()["needs_review"]
    reviewed = 0
    outcomes: Counter[str] = Counter()
    t1 = time.perf_counter()
    while True:
        page = client.get("/v1/queue", params={"limit": 100}, headers=AUTH).json()
        if not page:
            break
        for item in page:
            decision = oracle(item)
            body = {
                "post_id": item["post"]["post_id"],
                "reviewer_id": REVIEWERS[reviewed % len(REVIEWERS)],
                "decision": decision,
                "note": "drill",
            }
            r = client.post("/v1/reviews", json=body, headers=AUTH)
            r.raise_for_status()
            reviewed += 1
            same = decision["action"] == item["system_decision"]["action"]
            outcomes["confirmed" if same else "overturned"] += 1
    queue_s = time.perf_counter() - t1
    depth_end = len(client.get("/v1/queue", params={"limit": 500}, headers=AUTH).json())

    # 3. appeals ----------------------------------------------------------------------
    con = sqlite3.connect(db)
    labelled = [
        json.loads(p)
        for (p,) in con.execute(
            "select payload from results where action != 'none' and post_id not in (select post_id from reviews)"
        )
    ]
    counter_first = sorted(labelled, key=lambda r: "[counter]" not in r["post"]["text"].lower())[:appeals]
    appeal_results: Counter[str] = Counter()
    negated_ok = True
    for i, res in enumerate(counter_first):
        pid = res["post"]["post_id"]
        r = client.post(
            "/v1/appeals",
            json={"post_id": pid, "appellant_id": res["post"]["author_id"], "text": "This label is wrong."},
            headers=AUTH,
        )
        r.raise_for_status()
        status = "overturned" if "[counter]" in res["post"]["text"].lower() else "upheld"
        resolver = REVIEWERS[i % len(REVIEWERS)]
        r = client.post(f"/v1/appeals/{quote(pid, safe='')}/resolve", json={"status": status, "resolver_id": resolver}, headers=AUTH)
        r.raise_for_status()
        appeal_results[status] += 1
        if status == "overturned" and repo.active_labels(pid):
            negated_ok = False
    # A2: the reviewer who decided a post cannot decide its appeal.
    reviewed_row = con.execute("select post_id, reviewer_id from reviews where action != 'none' limit 1").fetchone()
    a2_enforced = None
    if reviewed_row is not None:
        pid, reviewer = reviewed_row
        client.post("/v1/appeals", json={"post_id": pid, "appellant_id": "u", "text": "wrong"}, headers=AUTH)
        same = client.post(f"/v1/appeals/{quote(pid, safe='')}/resolve", json={"status": "upheld", "resolver_id": reviewer}, headers=AUTH)
        other = next(r for r in REVIEWERS if r != reviewer)
        diff = client.post(f"/v1/appeals/{quote(pid, safe='')}/resolve", json={"status": "upheld", "resolver_id": other}, headers=AUTH)
        a2_enforced = same.status_code == 409 and diff.status_code == 200
        appeal_results["upheld"] += int(diff.status_code == 200)

    # 4. Discord in dry-run ------------------------------------------------------------
    sink = DiscordSink(bot=None, dry_run=True)
    discord_cases = {
        "benign": "see you all at the meetup",
        "sev2": "[insult] you are useless",
        "sev3_below_strict": "[threat] watch it",
        "sev3_strict": "[threat] [hate] [group:religion] watch it",
    }
    discord_plans: dict[str, list[str]] = {}
    for i, (name, text) in enumerate(discord_cases.items()):
        post = PostRecord(post_id=f"discord-{i}", platform="discord", author_id=f"d{i}", text=text, uri=f"111/{900 + i}")
        out = service.handle(post)
        assert out.result is not None
        discord_plans[name] = sink.planned(out.result)
        asyncio.run(sink.apply_async(out.result))
    discord_ok = (
        discord_plans["benign"] == []
        and discord_plans["sev2"] == ["flag"]
        and discord_plans["sev3_below_strict"] == ["flag"]
        and discord_plans["sev3_strict"] == ["flag", "delete"]
        and all(step.startswith("dry-run:") for step, _ in sink.performed)
    )

    # 5. audit export and validation -----------------------------------------------------
    jsonl = client.get("/v1/audit/export", params={"format": "jsonl"}, headers=AUTH).text
    (out_dir / "audit.jsonl").write_text(jsonl, encoding="utf-8")
    rows = parse_jsonl(jsonl)
    validation = validate_records(rows)
    chain_ok, chain_n, chain_bad = verify_chain(rows)
    csv_text = client.get("/v1/audit/export", params={"format": "csv"}, headers=AUTH).text
    (out_dir / "audit.csv").write_text(csv_text, encoding="utf-8")
    csv_validation = validate_records(parse_csv(csv_text))
    window = client.get(
        "/v1/audit/export",
        params={"format": "jsonl", "since": rows[len(rows) // 2]["created_at"]},
        headers=AUTH,
    ).text
    server_check = client.get("/v1/audit/validate", headers=AUTH).json()

    # idempotency: the same day again must not create a single new decision
    results_before = con.execute("select count(*) from results").fetchone()[0]
    audit_before = len(rows)
    service2 = IngestService(pipeline, repo, settings.dedupe_window_hours)
    second = asyncio.run(runner.replay(settings, day_file, service=service2))
    results_after = con.execute("select count(*) from results").fetchone()[0]
    audit_after = con.execute("select count(*) from audit").fetchone()[0]

    # identifiers, deletions, write-back, signals
    texts = con.execute("select author_id, payload from posts").fetchall()
    leaked = sum(
        1
        for author, payload in texts
        if "did:" in author or "did:" in json.loads(payload)["text"] or ".synthetic.test" in json.loads(payload)["text"]
    )
    deleted_uris = [
        f"at://{e['did']}/app.bsky.feed.post/{e['commit']['rkey']}"
        for e in events
        if e.get("kind") == "commit" and e["commit"].get("operation") == "delete"
    ]
    deletions_ok = all(repo.get_post(u) is None and repo.is_tombstoned(u) for u in deleted_uris)
    automated_per_post = Counter(r["post_id"] for r in rows if r["automated"])
    training = con.execute("select count(*) from training_store").fetchone()[0]
    reviewed_posts = con.execute("select count(*) from reviews").fetchone()[0]
    appeal_rows = con.execute("select count(*) from appeals where status != 'open'").fetchone()[0]
    appeal_only = con.execute(
        "select count(*) from appeals where status != 'open' and post_id not in (select post_id from reviews)"
    ).fetchone()[0]
    clauses = Counter(json.loads(p)["system_decision"]["policy_clause"] for (p,) in con.execute("select payload from results"))
    tr_out = out_dir / "reviewer_feedback.jsonl"
    with tr_out.open("w", encoding="utf-8") as fh:
        for row in repo.training_rows(limit=100_000):
            fh.write(json.dumps(row, default=str) + "\n")
    labels = repo.label_counts()

    checks = {
        "queue cleared (0 items left)": depth_end == 0,
        "every exported record has all Article 17 fields (JSONL)": validation["ok"],
        "every exported record has all Article 17 fields (CSV)": csv_validation["ok"],
        "audit hash chain intact": chain_ok and server_check["chain"]["ok"],
        "audit table rejects UPDATE/DELETE": _guard_blocks(con),
        "no post decided twice (redeliveries and second replay)": results_after == results_before
        and audit_after == audit_before
        and max(automated_per_post.values()) == 1,
        "author deletions honoured and tombstoned": deletions_ok and frames["deletes"] > 0,
        "no raw DID or handle in stored text/author": leaked == 0,
        "appeals exercised; overturned labels negated": appeal_results["overturned"] > 0 and negated_ok,
        "appeal decided by a different reviewer (A2)": a2_enforced is True,
        "write-back: one training row per reviewed or appealed post": training == reviewed_posts + appeal_only,
        "pile_on (R5) and repeat_targeting (R6) fired": clauses.get("R5", 0) > 0 and clauses.get("R6", 0) > 0,
        "Discord: flag always, enforcement only above strict, dry-run": discord_ok,
        "live ingest gate closed without ethics approval": bool(live_ingest_problems(Settings(_env_file=None))),
    }
    report = {
        "posts_generated": posts,
        "hours": hours,
        "frames": frames,
        "ingest": ingest_summary.get("ingest"),
        "ingest_seconds": round(ingest_s, 2),
        "ingest_posts_per_second": round(frames["posts"] / ingest_s, 1) if ingest_s else None,
        "queue": {
            "depth_at_start": depth_start,
            "reviewed": reviewed,
            "outcomes": dict(outcomes),
            "api_seconds": round(queue_s, 2),
            "api_items_per_second": round(reviewed / queue_s, 1) if queue_s else None,
            "reviewer_hours_at_15s_per_item": round(reviewed * SECONDS_PER_ITEM / 3600, 2),
            "flagged_share_of_posts": round(depth_start / max(1, frames["posts"]), 3),
        },
        "appeals": dict(appeal_results),
        "appeal_rows_resolved": appeal_rows,
        "labels": labels,
        "discord_dry_run_plans": discord_plans,
        "audit": {
            "records": validation["records"],
            "valid": validation["valid"],
            "csv_valid": csv_validation["valid"],
            "chain_checked": chain_n,
            "chain_first_bad": chain_bad,
            "windowed_export_records": len(parse_jsonl(window)),
        },
        "second_replay": second.get("ingest"),
        "training_rows": training,
        "decisions_by_clause": dict(clauses),
        "files": {k: str(out_dir / f) for k, f in (("day", "day.jsonl"), ("audit_jsonl", "audit.jsonl"), ("audit_csv", "audit.csv"), ("training", tr_out.name))},
        "checks": checks,
        "ok": all(checks.values()),
    }
    con.close()
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _guard_blocks(con: sqlite3.Connection) -> bool:
    for stmt in ("update audit set post_id = 'x'", "delete from audit"):
        try:
            con.execute(stmt)
            con.rollback()
            return False
        except sqlite3.DatabaseError:
            con.rollback()
    return True


def print_report(r: dict[str, Any]) -> None:
    q = r["queue"]
    print(f"Ingest: {r['frames']['posts']} posts, {r['frames']['deletes']} deletes, {r['frames']['skipped']} skipped "
          f"frames in {r['ingest_seconds']} s ({r['ingest_posts_per_second']} posts/s)")
    print(f"Bands: {r['ingest']['by_band']}  actions: {r['ingest']['by_action']}")
    print(f"Queue: {q['depth_at_start']} items flagged for review ({q['flagged_share_of_posts']:.1%} of posts); "
          f"cleared {q['reviewed']} via /v1/reviews in {q['api_seconds']} s ({q['api_items_per_second']} items/s); "
          f"outcomes {q['outcomes']}; about {q['reviewer_hours_at_15s_per_item']} reviewer-hours at 15 s per item")
    print(f"Appeals: {r['appeals']}  labels: {r['labels']}")
    a = r["audit"]
    print(f"Audit: {a['records']} records, {a['valid']} valid (JSONL), {a['csv_valid']} valid (CSV), "
          f"chain checked {a['chain_checked']}")
    print(f"Second replay of the same day: {r['second_replay']['duplicate_uri']} duplicates, "
          f"{r['second_replay']['tombstoned']} tombstoned, {r['second_replay']['processed']} newly processed")
    for name, ok in r["checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print("DRILL " + ("PASSED" if r["ok"] else "FAILED"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--posts", type=int, default=3000)
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--appeals", type=int, default=12)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "drill"))
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    report = run(args.posts, args.hours, args.seed, Path(args.out_dir), args.appeals)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    print_report(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["run", "oracle", "timedelta"]
