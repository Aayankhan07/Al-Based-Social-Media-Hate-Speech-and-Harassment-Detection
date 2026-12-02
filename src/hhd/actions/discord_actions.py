"""Discord action sink: timeout, delete and warn via discord.py objects.

The sink is written against duck-typed ``bot``/``channel``/``message`` objects
so it is unit-tested with small fakes and no gateway connection.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any

from hhd.schemas import ModerationResult

log = logging.getLogger(__name__)

TIMEOUT_DURATION = timedelta(hours=1)
WARN_TEXT = "This message was flagged under policy clause {clause}. Please keep it civil."


def parse_discord_uri(uri: str) -> tuple[int, int]:
    """``"<channel_id>/<message_id>"`` -> ``(channel_id, message_id)``."""
    channel_id, _, message_id = uri.partition("/")
    if not channel_id or not message_id:
        raise ValueError(f"not a discord uri: {uri!r}")
    return int(channel_id), int(message_id)


class DiscordSink:
    """Implements ``ActionSink`` for Discord messages."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot

    async def _fetch_message(self, uri: str) -> Any:
        channel_id, message_id = parse_discord_uri(uri)
        channel = self.bot.get_channel(channel_id)
        if channel is None:
            channel = await self.bot.fetch_channel(channel_id)
        return await channel.fetch_message(message_id)

    async def apply_async(self, result: ModerationResult) -> None:
        action = result.system_decision.action
        if result.post.platform != "discord" or action == "none" or not result.post.uri:
            return
        message = await self._fetch_message(result.post.uri)
        reason = f"hhd {result.system_decision.policy_clause} severity {result.system_decision.severity}"
        if action == "timeout":
            await message.author.timeout(TIMEOUT_DURATION, reason=reason)
        elif action == "delete":
            await message.delete()
        elif action == "warn":
            await message.reply(WARN_TEXT.format(clause=result.system_decision.policy_clause))
        elif action == "hide":
            # No "hide" on Discord: the closest safe equivalent is a warning reply.
            await message.reply(WARN_TEXT.format(clause=result.system_decision.policy_clause))

    def apply(self, result: ModerationResult) -> None:
        """Sync entry point: schedules ``apply_async`` on the bot's loop when it is
        running, otherwise runs it to completion."""
        coro = self.apply_async(result)
        loop = getattr(self.bot, "loop", None)
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(coro, loop)
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None:
            running.create_task(coro)
        else:
            asyncio.run(coro)


__all__ = ["DiscordSink", "parse_discord_uri", "TIMEOUT_DURATION"]
