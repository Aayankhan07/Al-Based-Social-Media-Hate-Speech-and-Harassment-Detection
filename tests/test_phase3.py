"""Phase 3: live pipeline and queue, exercised offline (no network, no accounts)."""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from hhd.actions.labels import label_values_for, restriction_for
from hhd.api import deps
from hhd.api.app import create_app
from hhd.audit import make_audit
from hhd.audit_export import parse_csv, parse_jsonl, validate_record, validate_records, verify_chain
from hhd.config import Settings
from hhd.ingest import jetstream as js
from hhd.ingest import runner
from hhd.ingest.discord_bot import message_to_post
from hhd.ingest.pseudonym import pseudonymise, scrub_mentions
from hhd.ingest.service import IngestService
from hhd.schemas import AuditRecord, Decision, PostRecord, ReviewDecision

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "data" / "fixtures" / "jetstream_sample.jsonl"
TOKEN = "p3-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROOT = "at://did:plc:synth00001/app.bsky.feed.post/root1"


def settings(**kw: Any) -> Settings:
    base: dict[str, Any] = dict(
        _env_file=None,
        database_url="sqlite://",
        api_token=TOKEN,
        reasoner_provider="stub",
        pseudonym_salt="test-salt",
        labeler_token=None,
    )
    base.update(kw)
    return Settings(**base)


def event(rkey: str, text_: str, did: str = "did:plc:synth00009", time_us: int = 1_000_000, **record: Any) -> dict:
    rec = {"$type": "app.bsky.feed.post", "text": text_, "createdAt": "2026-11-30T10:00:00Z", **record}
    return {
        "did": did,
        "time_us": time_us,
        "kind": "commit",
        "commit": {"operation": "create", "collection": "app.bsky.feed.post", "rkey": rkey, "record": rec, "cid": "c"},
    }


def delete_event(rkey: str, did: str = "did:plc:synth00009", time_us: int = 2_000_000) -> dict:
    return {"did": did, "time_us": time_us, "kind": "commit", "commit": {"operation": "delete", "collection": "app.bsky.feed.post", "rkey": rkey}}


@pytest.fixture
def offline() -> Iterator[tuple[Settings, Any, Any, Any, IngestService]]:
    s = settings()
    pipeline, repo, labeler = runner.build_offline_pipeline(s)
    yield s, pipeline, repo, labeler, IngestService(pipeline, repo, s.dedupe_window_hours)


@pytest.fixture
def client(offline: tuple[Settings, Any, Any, Any, IngestService]) -> Iterator[TestClient]:
    s, pipeline, repo, labeler, service = offline
    deps.reset_state()
    app = create_app()
    app.dependency_overrides[deps.get_settings] = lambda: s
    app.dependency_overrides[deps.get_repo] = lambda: repo
    app.dependency_overrides[deps.get_pipeline] = lambda: pipeline
    app.dependency_overrides[deps.get_labeler] = lambda: labeler
    app.dependency_overrides[deps.get_ingest_service] = lambda: service
    with TestClient(app) as c:
        yield c
    deps.reset_state()


def post_body(post_id: str, text_: str, **kw: Any) -> dict[str, Any]:
    return {"post": {"post_id": post_id, "platform": "bluesky", "author_id": "a1", "text": text_, "uri": post_id, **kw}}


# ---------------------------------------------------------------------------
# pseudonymisation and field minimisation (FR-08, NFR-05)
# ---------------------------------------------------------------------------


def test_pseudonymise_is_hmac_sha256() -> None:
    expected = hmac.new(b"k", b"did:plc:abc", hashlib.sha256).hexdigest()[:16]
    assert pseudonymise("did:plc:abc", "k") == expected


def test_scrub_mentions_facets_handles_and_discord() -> None:
    tag = "@alice.synthetic.test"
    facets = [{"index": {"byteStart": 0, "byteEnd": len(tag)}, "features": [{"$type": "app.bsky.richtext.facet#mention", "did": "did:plc:alice"}]}]
    out = scrub_mentions(f"{tag} hi and @bob.example.test, mail me at x@example.org <@1234>", "s", facets)
    assert "alice" not in out and "bob" not in out and "1234" not in out
    assert out.count("@user_") == 3
    assert "x@example.org" in out  # e-mail addresses are not mentions


def test_parse_keeps_only_allowed_fields_and_scrubs() -> None:
    ev = event(
        "k1",
        "@carol.synthetic.test look",
        facets=[{"index": {"byteStart": 0, "byteEnd": 21}, "features": [{"$type": "app.bsky.richtext.facet#mention", "did": "did:plc:carol"}]}],
        embed={"$type": "app.bsky.embed.images", "images": [{"alt": "x"}]},
        labels={"values": []},
    )
    post = js.parse_jetstream_event(ev, salt="s")
    assert post is not None
    dumped = json.dumps(post.model_dump(mode="json"))
    assert "carol" not in dumped and "embed" not in dumped and "images" not in dumped
    assert "did:plc:synth00009" not in post.author_id and "did:" not in post.text


def test_discord_message_mentions_scrubbed() -> None:
    class Obj:
        def __init__(self, **kw: Any) -> None:
            self.__dict__.update(kw)

    msg = Obj(id=5, content="hey <@!42> stop", author=Obj(id=7, bot=False), channel=Obj(id=9), reference=None, created_at=None, guild=Obj(id=1))
    msg.created_at = __import__("datetime").datetime(2026, 1, 1)
    post = message_to_post(msg, "s")
    assert "42" not in post.text and "@user_" in post.text


# ---------------------------------------------------------------------------
# Jetstream: cursor, gaps, deletes, gate (FR-01, FR-03)
# ---------------------------------------------------------------------------


def test_cursor_checkpoints_every_30_seconds_of_wall_time(tmp_path: Path) -> None:
    now = [0.0]
    state = js.CursorState(tmp_path / "c", every=10_000, interval_s=30.0, clock=lambda: now[0])
    state.advance(100)
    assert js.read_cursor(tmp_path / "c") is None
    now[0] = 31.0
    state.advance(200)
    assert js.read_cursor(tmp_path / "c") == 200
    assert state.resume_cursor(overlap_s=0.0001) == 100
    assert js.CursorState(None).resume_cursor() is None


async def test_gap_monitor_and_delete_dispatch(tmp_path: Path) -> None:
    gaps: list[tuple[int, int]] = []
    monitor = js.GapMonitor(threshold_s=60, on_gap=lambda a, b: gaps.append((a, b)))
    monitor.expect(1_000_000)
    deleted: list[str] = []
    seen: list[str] = []

    async def handler(post: PostRecord) -> None:
        seen.append(post.post_id)

    async def on_delete(uri: str) -> None:
        deleted.append(uri)

    async def frames() -> Any:
        for f in (event("a", "hi", time_us=1_000_000 + 600 * 1_000_000), delete_event("a", time_us=700 * 1_000_000)):
            yield json.dumps(f)

    stats = js.ConsumeStats()
    await js.consume(frames(), handler, js.CursorState(None), "s", on_delete=on_delete, gaps=monitor, stats=stats)
    assert gaps == [(1_000_000, 601_000_000)]
    assert deleted == ["at://did:plc:synth00009/app.bsky.feed.post/a"]
    assert stats.posts == 1 and stats.deletes == 1


async def test_live_jetstream_refuses_without_ethics_approval(tmp_path: Path) -> None:
    s = settings(pseudonym_salt="")
    problems = js.live_ingest_problems(s)
    assert len(problems) == 3
    with pytest.raises(js.LiveIngestNotApproved):
        await js.run_jetstream(s, lambda p: None, tmp_path / "c")  # type: ignore[arg-type,return-value]
    ok = settings(live_ingest_approved=True, ethics_approval_ref="UREC-2027-001")
    assert js.live_ingest_problems(ok) == []


def test_cli_live_ingest_refused(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from hhd import cli

    monkeypatch.setattr(cli, "get_settings", lambda: settings())
    assert cli.main(["ingest", "jetstream"]) == 3
    assert cli.main(["jetstream"]) == 3
    assert "HHD_LIVE_INGEST_APPROVED" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Ingest service: idempotency, deletions, threads, score once (FR-01, FR-02, FR-07)
# ---------------------------------------------------------------------------


def test_ingest_service_idempotent_threads_deletes_and_score_once(offline: Any) -> None:
    s, pipeline, repo, _labeler, service = offline
    calls: list[int] = []
    inner = pipeline.scorer.inner
    orig = inner.score_texts
    inner.score_texts = lambda texts: (calls.append(len(texts)), orig(texts))[1]

    root = PostRecord(post_id=ROOT, platform="bluesky", author_id="t", text="my post", uri=ROOT)
    reply = PostRecord(
        post_id=ROOT + "r", platform="bluesky", author_id="x", text="[insult] you", uri=ROOT + "r",
        reply_parent=ROOT, reply_root=ROOT, parent_author_id="t",
    )
    assert service.handle(root).status == "processed"
    out = service.handle(reply)
    assert out.status == "processed" and out.had_parent_context
    assert service.handle(reply).status == "duplicate_uri"  # at-least-once redelivery
    assert [p.post_id for p in repo.thread(ROOT)] == [ROOT, ROOT + "r"]

    copy = reply.model_copy(update={"post_id": ROOT + "c", "uri": ROOT + "c"})
    n_calls = len(calls)
    assert service.handle(copy).duplicate_of == ROOT + "r"
    assert len(calls) == n_calls  # identical text scored once

    service.delete(ROOT + "r")
    assert repo.get_post(ROOT + "r") is None and repo.get_result(ROOT + "r") is None
    assert repo.is_tombstoned(ROOT + "r")
    assert service.handle(reply).status == "tombstoned"
    assert len(repo.audit_for_post(ROOT + "r")) == 1  # audit survives deletion


async def test_replay_fixture_through_live_path(tmp_path: Path) -> None:
    assert FIXTURE.exists(), "run scripts/make_jetstream_fixture.py"
    s = settings(database_url=f"sqlite:///{(tmp_path / 'r.db').as_posix()}")
    summary = await runner.replay(s, FIXTURE)
    frames, ingest = summary["frames"], summary["ingest"]
    assert frames["errors"] == 0 and frames["deletes"] >= 3
    assert ingest["duplicate_uri"] >= 1 and ingest["with_parent_context"] > 0
    assert ingest["by_band"].get("escalate", 0) > 0 and ingest["by_band"].get("auto_label", 0) > 0
    again = await runner.replay(s, FIXTURE)
    assert again["ingest"]["processed"] == 0


def test_fixture_is_synthetic() -> None:
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        assert ev["did"].startswith("did:plc:synth")
        rec = ev.get("commit", {}).get("record") or {}
        for facet in rec.get("facets", []):
            assert facet["features"][0]["did"].startswith("did:plc:synth")
        if "text" in rec:
            assert "@" not in rec["text"] or ".synthetic.test" in rec["text"]


# ---------------------------------------------------------------------------
# Audit log (FR-32, NFR-08)
# ---------------------------------------------------------------------------


def _result(offline: Any, text_: str = "[hate] x", pid: str = ROOT) -> Any:
    _s, pipeline, *_ = offline
    return pipeline.process(PostRecord(post_id=pid, platform="bluesky", author_id="a", text=text_, uri=pid))


def test_audit_records_are_complete_chained_and_append_only(offline: Any) -> None:
    s, _p, repo, *_ = offline
    result = _result(offline)
    review = ReviewDecision(post_id=ROOT, reviewer_id="m_01", decision=Decision(policy_clause="E1"))
    repo.append_audit(make_audit(review, s, automated=False, result=result))
    rows = [r.model_dump(mode="json") for r in repo.iter_audit()]
    assert len(rows) == 2
    assert validate_records(rows)["ok"], validate_records(rows)
    assert verify_chain(rows) == (True, 2, None)
    assert rows[0]["decided_by"] == "fast_tier" and rows[1]["decided_by"] == "reviewer"
    assert rows[0]["restriction"].startswith("label:hate-speech")

    tampered = [dict(rows[0]), rows[1]]
    tampered[0]["decision"] = dict(tampered[0]["decision"], action="none")
    assert verify_chain(tampered)[0] is False

    with repo.engine.connect() as conn:
        for stmt in ("UPDATE audit SET post_id = 'x'", "DELETE FROM audit"):
            with pytest.raises(Exception, match="append-only"):
                conn.execute(text(stmt))


def test_validator_rejects_incomplete_records(offline: Any) -> None:
    s, *_ = offline
    legacy = AuditRecord(
        audit_id="a", post_id="p", platform="bluesky", content_ref="c", decision=Decision(),
        ground={"basis": "terms", "policy_clause": "none", "policy_version": "v"}, automated=True,
        model_version="m", policy_version="v",
    ).model_dump(mode="json")
    problems = validate_record(legacy)
    assert any("facts.summary" in p for p in problems)
    assert any("ground.explanation" in p for p in problems)
    assert any("record_hash" in p for p in problems)
    human = make_audit(ReviewDecision(post_id="p", reviewer_id="r", decision=Decision()), s, automated=False)
    bad = human.model_dump(mode="json") | {"reviewer_id": None, "record_hash": "h"}
    assert any("reviewer_id" in p for p in validate_record(bad))


def test_labels_and_restrictions() -> None:
    d = Decision(action="warn", category="harassment", severity=2, policy_clause="R5")
    assert label_values_for(d) == {"harassment"}
    assert label_values_for(d, reviewer_confirmed=True) == {"harassment", "pile-on"}
    assert label_values_for(Decision(action="none", category="hate")) == set()
    assert restriction_for(Decision(action="delete", category="hate", severity=3), "discord", "timeout") == ("discord:timeout", "PT1H")
    assert restriction_for(Decision(action="warn", category="hate", severity=2), "discord") == ("discord:flag", None)


# ---------------------------------------------------------------------------
# API end to end on SQLite (/v1)
# ---------------------------------------------------------------------------


def test_v1_moderate_review_negation_and_export(client: TestClient, offline: Any) -> None:
    _s, _p, repo, labeler, _svc = offline
    r = client.post("/v1/moderate", json=post_body(ROOT, "[counter] calling out [hate] is right"), headers=AUTH)
    assert r.status_code == 200 and r.json()["system_decision"]["action"] == "warn"
    assert repo.active_labels(ROOT) == {"hate-speech"}
    assert client.get(f"/v1/results/{quote(ROOT, safe='')}", headers=AUTH).status_code == 200
    assert client.post("/moderate", json=post_body(ROOT + "2", "hello"), headers=AUTH).status_code == 200  # alias

    review = {"post_id": ROOT, "reviewer_id": "m_01", "decision": {"action": "none", "policy_clause": "E1"}}
    assert client.post("/v1/reviews", json=review, headers=AUTH).status_code == 201
    assert repo.active_labels(ROOT) == set()  # FR-26: overturn negates
    assert labeler.emitted[-1]["negate"] is True and labeler.emitted[-1]["label"] == "hate-speech"
    assert repo.training_rows()[0]["provenance"]["reviewer_id"] == "m_01"

    jsonl = client.get("/v1/audit/export", params={"format": "jsonl"}, headers=AUTH)
    assert jsonl.headers["content-type"].startswith("application/x-ndjson")
    rows = parse_jsonl(jsonl.text)
    assert len(rows) == 3 and validate_records(rows)["ok"] and verify_chain(rows)[0]
    csv_rows = parse_csv(client.get("/v1/audit/export", params={"format": "csv"}, headers=AUTH).text)
    assert validate_records(csv_rows)["ok"]
    later = client.get("/v1/audit/export", params={"since": rows[-1]["created_at"]}, headers=AUTH)
    assert len(parse_jsonl(later.text)) == 1
    check = client.get("/v1/audit/validate", headers=AUTH).json()
    assert check["ok"] and check["chain"]["ok"]
    assert client.get("/v1/audit/export", headers={}).status_code == 401


def test_v1_appeal_flow_negates_writes_back_and_audits(client: TestClient, offline: Any) -> None:
    _s, _p, repo, _l, _svc = offline
    client.post("/v1/moderate", json=post_body(ROOT, "[counter] calling out [hate] is right"), headers=AUTH)
    other = ROOT + "b"
    client.post("/v1/moderate", json=post_body(other, "[insult] you fool"), headers=AUTH)
    client.post("/v1/reviews", json={"post_id": other, "reviewer_id": "m_01", "decision": {"action": "warn", "category": "harassment", "severity": 2, "policy_clause": "R1"}}, headers=AUTH)

    for pid in (ROOT, other):
        assert client.post("/v1/appeals", json={"post_id": pid, "appellant_id": "a1", "text": "wrong"}, headers=AUTH).status_code == 201
    # A2: the reviewer of the post cannot decide its appeal
    same = client.post(f"/v1/appeals/{quote(other, safe='')}/resolve", json={"status": "upheld", "resolver_id": "m_01"}, headers=AUTH)
    assert same.status_code == 409
    assert client.post(f"/v1/appeals/{quote(other, safe='')}/resolve", json={"status": "upheld", "resolver_id": "m_02"}, headers=AUTH).status_code == 200

    r = client.post(f"/v1/appeals/{quote(ROOT, safe='')}/resolve", json={"status": "overturned", "resolver_id": "m_02", "note": "counter speech"}, headers=AUTH)
    assert r.status_code == 200 and r.json()["status"] == "overturned"
    assert repo.active_labels(ROOT) == set()
    rows = {row["post_id"]: row for row in repo.training_rows()}
    assert rows[ROOT]["provenance"]["source"] == "appeal_overturned" and rows[ROOT]["label"]["action"] == "none"
    appeal_audit = repo.audit_for_post(ROOT)[-1]
    assert appeal_audit.source == "appeal" and appeal_audit.decided_by == "appeal_reviewer"
    assert appeal_audit.supersedes == repo.audit_for_post(ROOT)[0].audit_id
    assert "appealed" in appeal_audit.timestamps and appeal_audit.facts["resolver_note"] == "counter speech"
    assert validate_record(appeal_audit.model_dump(mode="json")) == []


def test_v1_ingest_delete_and_thread(client: TestClient, offline: Any) -> None:
    _s, _p, repo, *_ = offline
    assert client.post("/v1/ingest", json=post_body(ROOT, "root post"), headers=AUTH).json()["status"] == "processed"
    reply = post_body(ROOT + "r", "[maybe] hmm", reply_parent=ROOT, reply_root=ROOT)
    out = client.post("/v1/ingest", json=reply, headers=AUTH).json()
    assert out["status"] == "processed" and out["had_parent_context"] is True
    assert client.post("/v1/ingest", json=reply, headers=AUTH).json()["status"] == "duplicate_uri"
    thread = client.get("/v1/threads", params={"root": ROOT}, headers=AUTH).json()
    assert [p["post_id"] for p in thread] == [ROOT, ROOT + "r"]
    gone = client.post("/v1/ingest/delete", json={"uri": ROOT + "r"}, headers=AUTH).json()
    assert gone["removed"]["posts"] == 1
    assert client.post("/v1/ingest", json=reply, headers=AUTH).json()["status"] == "tombstoned"


def test_openapi_lists_v1_only(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/moderate" in paths and "/v1/audit/export" in paths and "/moderate" not in paths


# ---------------------------------------------------------------------------
# Retention, CLI export/validate, and the day drill
# ---------------------------------------------------------------------------


def test_retention_keeps_open_appeals(offline: Any) -> None:
    from datetime import timedelta

    from hhd.schemas import Appeal, utcnow

    _s, _p, repo, *_ = offline
    _result(offline, pid=ROOT)
    _result(offline, pid=ROOT + "2")
    repo.create_appeal(Appeal(post_id=ROOT, appellant_id="a", text="t"))
    removed = repo.purge_before(utcnow() + timedelta(seconds=5))
    assert removed["posts"] == 1 and repo.get_post(ROOT) is not None and repo.get_post(ROOT + "2") is None
    assert len(list(repo.iter_audit())) == 2


def test_cli_audit_export_and_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from hhd import cli

    db = f"sqlite:///{(tmp_path / 'a.db').as_posix()}"
    s = settings(database_url=db)
    pipeline, _repo, _ = runner.build_offline_pipeline(s)
    pipeline.process(PostRecord(post_id=ROOT, platform="bluesky", author_id="a", text="[insult] x", uri=ROOT))
    out = tmp_path / "audit.jsonl"
    assert cli.main(["audit", "export", "--db", db, "--out", str(out)]) == 0
    assert cli.main(["audit", "validate", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert cli.main(["audit", "export", "--db", db, "--format", "csv", "--out", str(tmp_path / "a.csv")]) == 0
    assert cli.main(["audit", "validate", str(tmp_path / "a.csv")]) == 0


def test_day_drill_small(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import replay_day

    report = replay_day.run(posts=160, hours=24, seed=3, out_dir=tmp_path, appeals=4)
    failed = [k for k, ok in report["checks"].items() if not ok]
    assert report["ok"], failed
