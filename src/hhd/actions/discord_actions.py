"""Discord action sink: ``flag`` always, ``timeout`` or ``delete`` only above the strict threshold.

Policy P2 and FR-27: every flagged message produces a mod-log entry (``flag``);
the author sees nothing unless the decision cleared the server's strict
threshold, which ``policy_matrix.decide`` encodes as the ``delete`` action. The
sink then applies the server's configured strict action (``delete`` or
``timeout``). ``dry_run`` logs what would happen and touches nothing on Discord,
which is how the bot runs before go-live.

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
STRICT_ACTIONS = frozenset({"delete", "timeout"})
FLAG_TEXT = "hhd flag: message {uri} | {category} severity {severity} | clause {clause} | action {action}"


def parse_discord_uri(uri: str) -> tuple[int, int]:
    """``"<channel_id>/<message_id>"`` -> ``(channel_id, message_id)``."""
    channel_id, _, message_id = uri.partition("/")
    if not channel_id or not message_id:
        raise ValueError(f"not a discord uri: {uri!r}")
    return int(channel_id), int(message_id)


class DiscordSink:
    """Implements ``ActionSink`` for Discord messages."""

    def __init__(
        self,
        bot: Any,
        *,
        dry_run: bool = False,
        mod_log_channel_id: int | None = None,
        strict_action: str = "delete",
    ) -> None:
        if strict_action not in STRICT_ACTIONS:
            raise ValueError(f"strict_action must be delete or timeout, got {strict_action!r}")
        self.bot = bot
        self.dry_run = dry_run
        self.mod_log_channel_id = mod_log_channel_id
        self.strict_action = strict_action
        self.performed: list[tuple[str, str]] = []

    @classmethod
    def from_settings(cls, bot: Any, settings: Any) -> DiscordSink:
        return cls(
            bot,
            dry_run=settings.discord_dry_run,
            mod_log_channel_id=settings.discord_mod_log_channel_id,
            strict_action=settings.discord_strict_action,
        )

    async def _channel(self, channel_id: int) -> Any:
        channel = self.bot.get_channel(channel_id)
        if channel is None:
            channel = await self.bot.fetch_channel(channel_id)
        return channel

    async def _fetch_message(self, uri: str) -> Any:
        channel_id, message_id = parse_discord_uri(uri)
        channel = await self._channel(channel_id)
        return await channel.fetch_message(message_id)

    def planned(self, result: ModerationResult) -> list[str]:
        """Steps this sink would take for ``result``: always ``flag``, then the strict action if any."""
        action = result.system_decision.action
        if result.post.platform != "discord" or action == "none" or not result.post.uri:
            return []
        steps = ["flag"]
        if action == "delete":
            steps.append(self.strict_action)
        elif action == "timeout":
            steps.append("timeout")
        return steps

    async def apply_async(self, result: ModerationResult) -> None:
        steps = self.planned(result)
        if not steps:
            return
        uri = result.post.uri or ""
        dec = result.system_decision
        if self.dry_run:
            for step in steps:
                self.performed.append((f"dry-run:{step}", uri))
            log.info("discord dry-run: would %s for %s (clause %s)", "+".join(steps), uri, dec.policy_clause)
            return
        text = FLAG_TEXT.format(
            uri=uri, category=dec.category, severity=dec.severity, clause=dec.policy_clause, action=dec.action
        )
        if self.mod_log_channel_id is not None:
            channel = await self._channel(self.mod_log_channel_id)
            await channel.send(text)
        else:
            log.info("discord flag (no mod-log channel configured): %s", text)
        self.performed.append(("flag", uri))
        if len(steps) == 1:
            return
        message = await self._fetch_message(uri)
        reason = f"hhd {dec.policy_clause} severity {dec.severity}"
        if steps[1] == "timeout":
            await message.author.timeout(TIMEOUT_DURATION, reason=reason)
        else:
            await message.delete()
        self.performed.append((steps[1], uri))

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


__all__ = ["DiscordSink", "parse_discord_uri", "TIMEOUT_DURATION", "STRICT_ACTIONS"]
