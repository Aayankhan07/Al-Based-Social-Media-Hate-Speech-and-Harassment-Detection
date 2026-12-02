"""LLM provider adapters for the Policy reasoner.

Every provider exposes `complete(system, messages, timeout_s) -> (raw_text, usage)`
where `usage` is `{"input_tokens": int, "output_tokens": int}`. `StubProvider`
is deterministic, network-free and used by tests and the offline demo.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

from hhd.schemas import TARGET_GROUPS

Message = dict[str, str]

log = logging.getLogger(__name__)


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, messages: list[Message], timeout_s: float) -> tuple[str, dict]: ...


# ---------------------------------------------------------------------------
# Stub provider (marker-driven)
# ---------------------------------------------------------------------------

_GROUP_RE = re.compile(r"\[group:([a-z_]+)\]")

# (marker, clause, category, severity) in priority order. Exceptions come first
# (policy section 9 step 5), then content clauses by severity.
_EXCEPTIONS: tuple[tuple[str, str], ...] = (("[counter]", "E1"), ("[reclaimed]", "E2"), ("[quote]", "E3"))
_CONTENT: tuple[tuple[str, str, str, int], ...] = (
    ("[threat]", "R2", "harassment", 3),
    ("[hate]", "H2", "hate", 2),
    ("[identity]", "R4", "harassment", 2),
    ("[sexual]", "R3", "harassment", 2),
    ("[insult]", "R1", "harassment", 2),
)
_EXCEPTION_RATIONALE = {
    "E1": "Counter speech that argues against hate; exception E1 applies.",
    "E2": "Reclaimed in-group use of a slur with no third-party hostility; exception E2 applies.",
    "E3": "Quoting hostile content to report or condemn it; exception E3 applies.",
}
_CONTENT_RATIONALE = {
    "R2": "Threat of harm against an identifiable individual; clause R2.",
    "H2": "Slur directed at a protected group; clause H2.",
    "R4": "Identity attack on an individual through a protected attribute; clause R4.",
    "R3": "Unwanted sexual content directed at an individual; clause R3.",
    "R1": "Targeted insult demeaning an identifiable individual; clause R1.",
}


class StubProvider:
    """Rule-based provider keyed on placeholder markers (never real slurs)."""

    name = "stub"
    model = "stub"

    @staticmethod
    def _user_text(messages: list[Message]) -> str:
        return "\n".join(m.get("content", "") for m in messages if m.get("role") == "user").lower()

    @staticmethod
    def decide(text: str) -> dict[str, Any]:
        low = text.lower()
        groups = [g for g in _GROUP_RE.findall(low) if g in TARGET_GROUPS]
        # Quoted decisive spans (optional schema field): the markers themselves, in text order.
        spans = sorted({m for m, *_ in _CONTENT if m in low}, key=low.find)
        for marker, clause in _EXCEPTIONS:
            if marker in low:
                return {
                    "violation": False,
                    "category": "none",
                    "target": groups,
                    "severity": 0,
                    "policy_clause": clause,
                    "rationale": _EXCEPTION_RATIONALE[clause],
                    "confidence": 0.9,
                }
        for marker, clause, category, severity in _CONTENT:
            if marker in low:
                target = groups if groups else (["other"] if clause in {"H2", "R4"} else [])
                return {
                    "violation": True,
                    "category": category,
                    "target": target,
                    "severity": severity,
                    "policy_clause": clause,
                    "rationale": _CONTENT_RATIONALE[clause],
                    "confidence": 0.9,
                    "spans": spans,
                }
        return {
            "violation": False,
            "category": "none",
            "target": [],
            "severity": 0,
            "policy_clause": "none",
            "rationale": "No attack on a protected group or individual is present.",
            "confidence": 0.9,
        }

    def complete(self, system: str, messages: list[Message], timeout_s: float) -> tuple[str, dict]:
        text = self._user_text(messages)
        out = self.decide(text)
        raw = json.dumps(out)
        usage = {"input_tokens": (len(system) + len(text)) // 4, "output_tokens": len(raw) // 4}
        return raw, usage


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


class AnthropicProvider:
    """Anthropic Messages API with the (large, shared) system prompt marked for prompt caching."""

    name = "anthropic"

    def __init__(self, model: str, api_key: str | None = None, client: Any | None = None, max_tokens: int = 400):
        self.model = model
        self.max_tokens = max_tokens
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
        self._client = client

    def complete(self, system: str, messages: list[Message], timeout_s: float) -> tuple[str, dict]:
        response = self._client.messages.create(
            model=self.model,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0,
            timeout=timeout_s,
        )
        text = "".join(getattr(block, "text", "") for block in response.content)
        usage = response.usage
        return text, {
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        }


# ---------------------------------------------------------------------------
# OpenAI-compatible (also serves local servers via base_url)
# ---------------------------------------------------------------------------


class ProviderStop(RuntimeError):
    """A provider error that retrying cannot fix soon (quota exhausted, request too large,
    bad credentials). Batch jobs stop on it and resume later from their cache."""


class ProviderQuotaExhausted(ProviderStop):
    """HTTP 429 whose retry-after is longer than the caller is willing to wait (daily quota)."""


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _retry_after_s(exc: BaseException) -> float | None:
    """Seconds from the ``retry-after`` header of an HTTP error, if the server sent one."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        return None
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _openai_usage(usage: Any) -> dict:
    out = {
        "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
    }
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None) if details is not None else None
    if cached is not None:
        out["cached_input_tokens"] = int(cached or 0)
    return out


class OpenAIProvider:
    """OpenAI chat completions; `base_url` points it at any OpenAI-compatible server.

    ``json_mode`` sends ``response_format={"type": "json_object"}``. Some compatible servers
    reject it, and Groq answers HTTP 400 (``json_validate_failed``) when the model's output is
    not valid JSON. In either case the call is retried once as a plain completion, and the
    reasoner's own JSON validation and repair path takes over from there.
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        name: str | None = None,
        json_mode: bool = True,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
        client_max_retries: int | None = None,
    ):
        self.model = model
        self.base_url = base_url
        self.name = name or ("local" if base_url else "openai")
        self.json_mode = json_mode
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        if client is None:
            import openai

            kwargs: dict[str, Any] = {"api_key": api_key or "not-needed", "base_url": base_url}
            if client_max_retries is not None:
                kwargs["max_retries"] = client_max_retries
            client = openai.OpenAI(**kwargs)
        self._client = client

    def _request(self, system: str, messages: list[Message], timeout_s: float, json_mode: bool) -> Any:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": 0,
            "timeout": timeout_s,
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        if self.max_completion_tokens:
            params["max_completion_tokens"] = self.max_completion_tokens
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
        return self._client.chat.completions.create(**params)

    def _create(self, system: str, messages: list[Message], timeout_s: float) -> Any:
        if not self.json_mode:
            return self._request(system, messages, timeout_s, json_mode=False)
        try:
            return self._request(system, messages, timeout_s, json_mode=True)
        except Exception as exc:
            if _status_code(exc) != 400:
                raise
            log.info("%s rejected JSON mode (HTTP 400); retrying as a plain completion", self.name)
            return self._request(system, messages, timeout_s, json_mode=False)

    def complete(self, system: str, messages: list[Message], timeout_s: float) -> tuple[str, dict]:
        response = self._create(system, messages, timeout_s)
        text = response.choices[0].message.content or ""
        return text, _openai_usage(response.usage)


# ---------------------------------------------------------------------------
# Groq (OpenAI-compatible, rate-limited)
# ---------------------------------------------------------------------------

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"
# Developer-plan requests per minute (console.groq.com/docs/rate-limits, checked 2026-12-02).
# Tokens per minute are 8K for gpt-oss-20b and gpt-oss-120b but only 2K for
# gpt-oss-safeguard-20b, which is smaller than the policy prompt (about 6K tokens).
# 429 responses are retried after their retry-after header.
GROQ_DEFAULT_RPM: dict[str, float] = {
    "openai/gpt-oss-safeguard-20b": 3.0,
    "openai/gpt-oss-20b": 30.0,
    "openai/gpt-oss-120b": 30.0,
}


class GroqProvider(OpenAIProvider):
    """Groq's OpenAI-compatible endpoint with client-side pacing and 429 handling.

    * Requests start at least ``60 / rpm`` seconds apart.
    * HTTP 429 is retried up to ``max_rate_retries`` times after the ``retry-after`` header
      (or exponential backoff when the header is absent). A retry-after longer than
      ``max_wait_s`` means the daily quota is gone, so ``ProviderQuotaExhausted`` is raised
      and a batch can stop and resume later from its cache.
    * HTTP 401, 403 and 413 (a request larger than the tokens-per-minute limit) raise
      ``ProviderStop`` at once, because retrying cannot help.

    ``sleep`` and ``clock`` are injectable so tests never wait. ``wait_s_total`` accumulates
    the time spent pacing and backing off, so callers can report latency without it.
    """

    def __init__(
        self,
        model: str = GROQ_DEFAULT_MODEL,
        api_key: str | None = None,
        client: Any | None = None,
        base_url: str = GROQ_BASE_URL,
        json_mode: bool = True,
        reasoning_effort: str | None = "low",
        max_completion_tokens: int | None = 1024,
        rpm: float | None = None,
        max_rate_retries: int = 5,
        max_wait_s: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        if client is None and not api_key:
            raise ValueError("Groq needs an API key: set HHD_GROQ_API_KEY or GROQ_API_KEY")
        super().__init__(
            model,
            base_url=base_url,
            api_key=api_key,
            client=client,
            name="groq",
            json_mode=json_mode,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=reasoning_effort,
            client_max_retries=0,  # 429s are handled here, honouring retry-after
        )
        self.rpm = float(rpm) if rpm else GROQ_DEFAULT_RPM.get(model, 3.0)
        self.min_interval_s = 60.0 / self.rpm if self.rpm > 0 else 0.0
        self.max_rate_retries = max_rate_retries
        self.max_wait_s = max_wait_s
        self._sleep = sleep
        self._clock = clock
        self._last_start: float | None = None
        self.wait_s_total = 0.0

    def _wait(self, seconds: float) -> None:
        if seconds > 0:
            self.wait_s_total += seconds
            self._sleep(seconds)

    def _pace(self) -> None:
        if self._last_start is not None and self.min_interval_s > 0:
            self._wait(self._last_start + self.min_interval_s - self._clock())
        self._last_start = self._clock()

    def complete(self, system: str, messages: list[Message], timeout_s: float) -> tuple[str, dict]:
        for attempt in range(self.max_rate_retries + 1):
            self._pace()
            try:
                return super().complete(system, messages, timeout_s)
            except Exception as exc:
                code = _status_code(exc)
                if code in (401, 403):
                    raise ProviderStop(f"groq rejected the credentials (HTTP {code})") from exc
                if code == 413:
                    raise ProviderStop(
                        f"groq: request larger than the tokens-per-minute limit for {self.model} "
                        f"(HTTP 413); try {GROQ_DEFAULT_MODEL} or a higher tier"
                    ) from exc
                if code != 429:
                    raise
                delay = _retry_after_s(exc)
                if delay is None:
                    delay = min(self.max_wait_s, 2.0 * (2**attempt))
                if delay > self.max_wait_s or attempt == self.max_rate_retries:
                    raise ProviderQuotaExhausted(
                        f"groq rate limit for {self.model} not lifting; retry after {delay:.0f} s"
                    ) from exc
                log.info("groq 429, waiting %.1f s (attempt %d)", delay, attempt + 1)
                self._wait(delay)
        raise RuntimeError("unreachable")  # pragma: no cover


__all__ = [
    "GROQ_BASE_URL",
    "GROQ_DEFAULT_MODEL",
    "GROQ_DEFAULT_RPM",
    "AnthropicProvider",
    "GroqProvider",
    "Message",
    "OpenAIProvider",
    "Provider",
    "ProviderQuotaExhausted",
    "ProviderStop",
    "StubProvider",
]
