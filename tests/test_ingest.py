"""Ingestion tests: pseudonymisation, Jetstream parsing and cursor logic, the
Discord message conversion and handler. No network."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from hhd.config import Settings
from hhd.ingest import jetstream as js
from hhd.ingest.discord_bot import (
    api_handler,
    handle_message,
    make_discord_bot,
    message_to_post,
    parse_guild_ids,
)
from hhd.ingest.pseudonym import default_salt, pseudonymise
from hhd.schemas import PostRecord

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    """Local override: pytest's numbered basetemp cannot be created on some Windows setups."""
    with tempfile.TemporaryDirectory(prefix="hhd-ingest-") as d:
        yield Path(d)


# ---------------------------------------------------------------------------
# pseudonym
# ---------------------------------------------------------------------------


def test_pseudonymise_is_stable_salted_and_short() -> None:
    a = pseudonymise("did:plc:abc", "s1")
    assert a == pseudonymise("did:plc:abc", "s1")
    assert len(a) == 16 and all(c in "0123456789abcdef" for c in a)
    assert a != pseudonymise("did:plc:abc", "s2")
    assert a != pseudonymise("did:plc:abd", "s1")


def test_default_salt_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HHD_PSEUDONYM_SALT", "env-salt")
    assert default_salt(Settings(_env_file=None)) == "env-salt"
    monkeypatch.delenv("HHD_PSEUDONYM_SALT")
    assert default_salt(None) == ""


# ---------------------------------------------------------------------------
# jetstream parsing
# ---------------------------------------------------------------------------


def jetstream_event(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "$type": "app.bsky.feed.post",
        "text": "hello there",
        "createdAt": "2026-12-02T10:00:00.000Z",
        "reply": {
            "root": {"uri": "at://did:plc:root/app.bsky.feed.post/r1", "cid": "cidroot"},
            "parent": {"uri": "at://did:plc:parent/app.bsky.feed.post/p1", "cid": "cidparent"},
        },
    }
    record.update(overrides.pop("record", {}))
    event = {
        "did": "did:plc:author",
        "time_us": 1_700_000_000_000_000,
        "kind": "commit",
        "commit": {
            "rev": "rev1",
            "operation": "create",
            "collection": "app.bsky.feed.post",
            "rkey": "k1",
            "record": record,
            "cid": "cid1",
        },
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(event.get(key), dict):
            event[key].update(value)
        else:
            event[key] = value
    return event


def test_parse_at_uri() -> None:
    assert js.parse_at_uri("at://did:plc:x/app.bsky.feed.post/abc") == ("did:plc:x", "app.bsky.feed.post", "abc")
    assert js.parse_at_uri("https://bsky.app/x") is None
    assert js.parse_at_uri("at://did:plc:x/only") is None


def test_parse_jetstream_event_full_reply() -> None:
    post = js.parse_jetstream_event(jetstream_event(), salt="s")
    assert post is not None
    assert post.platform == "bluesky"
    assert post.uri == "at://did:plc:author/app.bsky.feed.post/k1"
    assert post.post_id == post.uri
    assert post.cid == "cid1"
    assert post.text == "hello there"
    assert post.author_id == pseudonymise("did:plc:author", "s")
    assert post.parent_author_id == pseudonymise("did:plc:parent", "s")
    assert post.reply_parent == "at://did:plc:parent/app.bsky.feed.post/p1"
    assert post.reply_root == "at://did:plc:root/app.bsky.feed.post/r1"
    assert post.created_at == datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
    assert "did:plc:author" not in post.author_id


def test_parse_jetstream_event_top_level_post() -> None:
    ev = jetstream_event()
    del ev["commit"]["record"]["reply"]
    post = js.parse_jetstream_event(ev)
    assert post is not None
    assert post.reply_parent is None and post.reply_root is None and post.parent_author_id is None


@pytest.mark.parametrize(
    "mutate",
    [
        {"kind": "identity"},
        {"kind": "account"},
        {"commit": {"operation": "delete"}},
        {"commit": {"operation": "update"}},
        {"commit": {"collection": "app.bsky.feed.like"}},
        {"record": {"text": ""}},
        {"record": {"langs": ["pt"]}},
        {"record": {"langs": ["ja", "fr"]}},
    ],
)
def test_parse_jetstream_event_skips(mutate: dict[str, Any]) -> None:
    assert js.parse_jetstream_event(jetstream_event(**mutate)) is None


@pytest.mark.parametrize("langs", [None, ["en"], ["en-GB", "fr"], ["pt", "en"]])
def test_parse_jetstream_event_accepts_english(langs: list[str] | None) -> None:
    ev = jetstream_event(record={"langs": langs} if langs is not None else {})
    assert js.parse_jetstream_event(ev) is not None


def test_parse_jetstream_event_bad_created_at_falls_back_to_time_us() -> None:
    post = js.parse_jetstream_event(jetstream_event(record={"createdAt": "garbage"}))
    assert post is not None
    assert post.created_at == datetime.fromtimestamp(1_700_000_000, tz=UTC)


# ---------------------------------------------------------------------------
# cursor and consume
# ---------------------------------------------------------------------------


def test_build_url() -> None:
    assert js.build_url("wss://x/subscribe", None) == "wss://x/subscribe?wantedCollections=app.bsky.feed.post"
    assert js.build_url("wss://x/subscribe", 5) == "wss://x/subscribe?wantedCollections=app.bsky.feed.post&cursor=5"


def test_cursor_read_write(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "jetstream.cursor"
    assert js.read_cursor(path) is None
    js.write_cursor(path, 42)
    assert js.read_cursor(path) == 42
    path.write_text("not-a-number")
    assert js.read_cursor(path) is None


def test_cursor_state_checkpoints_every_n(tmp_path: Path) -> None:
    path = tmp_path / "c"
    state = js.CursorState(path, every=3)
    for i in range(1, 8):
        state.advance(i * 10)
    assert state.cursor == 70
    assert state.checkpoints == 2
    assert js.read_cursor(path) == 60
    state.flush()
    assert js.read_cursor(path) == 70


def test_default_checkpoint_every_is_1000(tmp_path: Path) -> None:
    assert js.CHECKPOINT_EVERY == 1000
    assert js.CursorState(tmp_path / "c").every == 1000


async def _aiter(items: list[Any]):
    for item in items:
        yield item


async def test_consume_handles_posts_and_checkpoints(tmp_path: Path) -> None:
    seen: list[PostRecord] = []

    async def handler(post: PostRecord) -> None:
        if post.text == "boom":
            raise RuntimeError("handler failed")
        seen.append(post)

    frames: list[str | bytes] = [
        json.dumps(jetstream_event(time_us=1)),
        json.dumps(jetstream_event(time_us=2, kind="identity")),
        b"not json",
        json.dumps(jetstream_event(time_us=3, record={"text": "boom"})),
        json.dumps(jetstream_event(time_us=4, record={"text": "second"})).encode(),
    ]
    state = js.CursorState(tmp_path / "cur", every=2)
    handled = await js.consume(_aiter(frames), handler, state, salt="s")
    assert handled == 2
    assert [p.text for p in seen] == ["hello there", "second"]
    assert state.cursor == 4
    assert state.events == 4
    assert js.read_cursor(tmp_path / "cur") == 4


async def test_run_jetstream_reconnects_with_backoff(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import websockets

    urls: list[str] = []
    sleeps: list[float] = []

    class FakeWS:
        def __init__(self, frames: list[str]) -> None:
            self.frames = frames

        async def __aenter__(self) -> FakeWS:
            return self

        async def __aexit__(self, *exc: Any) -> None:
            return None

        def __aiter__(self) -> Any:
            return _aiter(self.frames)

    def fake_connect(url: str, **kw: Any) -> FakeWS:
        urls.append(url)
        if len(urls) == 1:
            return FakeWS([json.dumps(jetstream_event(time_us=11))])
        raise OSError("down")

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    monkeypatch.setattr(websockets, "connect", fake_connect)
    monkeypatch.setattr(js.asyncio, "sleep", fake_sleep)
    seen: list[str] = []

    async def handler(post: PostRecord) -> None:
        seen.append(post.post_id)

    settings = Settings(
        _env_file=None,
        jetstream_url="wss://test/subscribe",
        jetstream_overlap_s=0,
        live_ingest_approved=True,
        ethics_approval_ref="TEST-001",
        pseudonym_salt="test-salt",
    )
    cursor = tmp_path / "cur"
    await js.run_jetstream(settings, handler, cursor, max_reconnects=3)
    assert len(seen) == 1
    assert urls[0].endswith("?wantedCollections=app.bsky.feed.post")
    assert all(u.endswith("&cursor=11") for u in urls[1:])
    assert js.read_cursor(cursor) == 11
    assert sleeps == [1.0, 2.0]


# ---------------------------------------------------------------------------
# discord
# ---------------------------------------------------------------------------


class Obj:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


def fake_message(content: str = "hi", bot: bool = False, reply_to: int | None = None, guild_id: int | None = 7) -> Obj:
    reference = None
    if reply_to is not None:
        reference = Obj(message_id=reply_to, resolved=Obj(author=Obj(id=999)))
    return Obj(
        id=200,
        content=content,
        author=Obj(id=42, bot=bot),
        channel=Obj(id=100),
        created_at=datetime(2026, 12, 2, tzinfo=UTC),
        reference=reference,
        guild=Obj(id=guild_id) if guild_id is not None else None,
    )


def test_message_to_post() -> None:
    post = message_to_post(fake_message(reply_to=150), salt="s")
    assert post.platform == "discord"
    assert post.post_id == "200"
    assert post.uri == "100/200"
    assert post.author_id == pseudonymise("42", "s")
    assert post.parent_author_id == pseudonymise("999", "s")
    assert post.reply_parent == "150"
    assert message_to_post(fake_message()).reply_parent is None


async def test_handle_message_filters() -> None:
    seen: list[PostRecord] = []

    async def handler(post: PostRecord) -> None:
        seen.append(post)

    assert await handle_message(fake_message(bot=True), handler) is False
    assert await handle_message(fake_message(content="   "), handler) is False
    assert await handle_message(fake_message(guild_id=8), handler, guild_ids={7}) is False
    assert await handle_message(fake_message(), handler, guild_ids={7}) is True
    assert await handle_message(fake_message(), handler) is True
    assert len(seen) == 2

    async def failing(post: PostRecord) -> None:
        raise RuntimeError("api down")

    assert await handle_message(fake_message(), failing) is False


def test_parse_guild_ids() -> None:
    assert parse_guild_ids("1, 2,x,") == {1, 2}
    assert parse_guild_ids("") == set()


async def test_api_handler_posts_to_ingest() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True})

    settings = Settings(_env_file=None, api_url="http://api.test/", api_token="tok")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    send = api_handler(settings, client)
    await send(message_to_post(fake_message()))
    assert captured[0].url == "http://api.test/v1/ingest"
    assert captured[0].headers["authorization"] == "Bearer tok"
    body = json.loads(captured[0].content)
    assert body["post"]["platform"] == "discord" and body["post"]["uri"] == "100/200"
    await client.aclose()


def test_make_discord_bot_sets_intents() -> None:
    import discord

    async def handler(post: PostRecord) -> None:
        return None

    bot = make_discord_bot(Settings(_env_file=None), handler)
    assert isinstance(bot, discord.Client)
    assert bot.intents.message_content is True
