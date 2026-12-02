"""Discord listener (stage 1): converts messages to ``PostRecord`` and hands them
to a handler, which by default POSTs them to the API's ``/v1/ingest`` endpoint
and returns the decision. The bot then applies it through ``DiscordSink``:
``flag`` to the mod-log always, ``timeout`` or ``delete`` only above the strict
threshold, and nothing at all in dry-run mode (the default)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from hhd.config import Settings
from hhd.ingest.pseudonym import default_salt, pseudonymise, scrub_mentions
from hhd.schemas import ModerationResult, PostRecord

log = logging.getLogger(__name__)

Handler = Callable[[PostRecord], Awaitable[ModerationResult | None]]


def message_to_post(message: Any, salt: str = "") -> PostRecord:
    """Map a discord.py ``Message`` (or a duck-typed fake) to a ``PostRecord``."""
    channel_id = getattr(message.channel, "id", None)
    reference = getattr(message, "reference", None)
    reply_parent = str(reference.message_id) if reference is not None else None
    parent_author: str | None = None
    resolved = getattr(reference, "resolved", None) if reference is not None else None
    if resolved is not None and getattr(resolved, "author", None) is not None:
        parent_author = pseudonymise(str(resolved.author.id), salt)
    return PostRecord(
        post_id=str(message.id),
        platform="discord",
        author_id=pseudonymise(str(message.author.id), salt),
        text=scrub_mentions(message.content, salt),
        created_at=message.created_at,
        reply_parent=reply_parent,
        reply_root=reply_parent,
        parent_author_id=parent_author,
        uri=f"{channel_id}/{message.id}",
    )


def _guild_allowed(message: Any, guild_ids: set[int]) -> bool:
    if not guild_ids:
        return True
    guild = getattr(message, "guild", None)
    return guild is not None and getattr(guild, "id", None) in guild_ids


def parse_guild_ids(raw: str) -> set[int]:
    return {int(part) for part in raw.split(",") if part.strip().isdigit()}


async def handle_message(message: Any, handler: Handler, salt: str = "", guild_ids: set[int] | None = None) -> bool:
    """Filter bots, empty messages and foreign guilds, then call ``handler``.
    Returns True if the message was forwarded."""
    author = message.author
    if getattr(author, "bot", False):
        return False
    if not isinstance(message.content, str) or not message.content.strip():
        return False
    if not _guild_allowed(message, guild_ids or set()):
        return False
    post = message_to_post(message, salt)
    try:
        await handler(post)
    except Exception:
        log.exception("discord: handler failed for message %s", post.post_id)
        return False
    return True


def api_handler(settings: Settings, client: httpx.AsyncClient | None = None) -> Handler:
    """Handler that POSTs each post to ``{api_url}/v1/ingest`` with the bearer token and
    returns the decision (None for a duplicate delivery or a deleted post)."""
    http = client or httpx.AsyncClient(timeout=30.0)

    async def _handler(post: PostRecord) -> ModerationResult | None:
        resp = await http.post(
            f"{settings.api_url.rstrip('/')}/v1/ingest",
            json={"post": post.model_dump(mode="json")},
            headers={"Authorization": f"Bearer {settings.api_token}"},
        )
        resp.raise_for_status()
        body = resp.json() if resp.content else {}
        if isinstance(body, dict) and body.get("status") == "processed" and body.get("result"):
            return ModerationResult.model_validate(body["result"])
        return None

    return _handler


def make_discord_bot(settings: Settings, handler: Handler | None = None) -> Any:
    """Build a ``discord.Client`` with the message-content intent wired to ``handler``;
    each returned decision is applied through ``DiscordSink`` (dry-run by default)."""
    import discord

    from hhd.actions.discord_actions import DiscordSink

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)
    salt = default_salt(settings)
    guild_ids = parse_guild_ids(settings.discord_guild_ids)
    decide = handler or api_handler(settings)
    sink = DiscordSink.from_settings(client, settings)

    async def forward(post: PostRecord) -> ModerationResult | None:
        result = await decide(post)
        if result is not None:
            await sink.apply_async(result)
        return result

    @client.event
    async def on_ready() -> None:  # pragma: no cover - needs gateway
        log.info("discord: logged in as %s", client.user)

    @client.event
    async def on_message(message: Any) -> None:
        await handle_message(message, forward, salt, guild_ids)

    return client


def run_discord(settings: Settings, handler: Handler | None = None) -> None:  # pragma: no cover
    from hhd.ingest.jetstream import require_live_ingest_approved

    require_live_ingest_approved(settings)  # Discord messages are live collection too
    if not settings.discord_token:
        raise SystemExit("HHD_DISCORD_TOKEN is not set")
    make_discord_bot(settings, handler).run(settings.discord_token)


__all__ = [
    "message_to_post",
    "handle_message",
    "api_handler",
    "make_discord_bot",
    "run_discord",
    "parse_guild_ids",
]
