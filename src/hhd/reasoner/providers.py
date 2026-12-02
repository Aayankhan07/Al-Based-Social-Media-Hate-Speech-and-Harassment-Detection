"""LLM provider adapters for the Policy reasoner.

Every provider exposes `complete(system, messages, timeout_s) -> (raw_text, usage)`
where `usage` is `{"input_tokens": int, "output_tokens": int}`. `StubProvider`
is deterministic, network-free and used by tests and the offline demo.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from hhd.schemas import TARGET_GROUPS

Message = dict[str, str]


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


class OpenAIProvider:
    """OpenAI chat completions; `base_url` points it at any OpenAI-compatible local server."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        name: str | None = None,
    ):
        self.model = model
        self.base_url = base_url
        self.name = name or ("local" if base_url else "openai")
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        self._client = client

    def complete(self, system: str, messages: list[Message], timeout_s: float) -> tuple[str, dict]:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, *messages],
            temperature=0,
            response_format={"type": "json_object"},
            timeout=timeout_s,
        )
        text = response.choices[0].message.content or ""
        usage = response.usage
        return text, {
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }


__all__ = ["Provider", "Message", "StubProvider", "AnthropicProvider", "OpenAIProvider"]
