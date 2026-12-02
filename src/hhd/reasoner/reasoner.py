"""Policy reasoner (stage 5): prompt, call provider, parse and validate strict JSON, retry, fall back."""

from __future__ import annotations

import json
import logging
import re
import time

from pydantic import ValidationError

from hhd.config import Settings
from hhd.reasoner.prompt import build_messages, load_policy, policy_clause_ids
from hhd.reasoner.providers import (
    GROQ_DEFAULT_MODEL,
    AnthropicProvider,
    GroqProvider,
    Message,
    OpenAIProvider,
    Provider,
    StubProvider,
)
from hhd.schemas import PostRecord, ReasonerOutput, ScoreRecord

log = logging.getLogger(__name__)

FAILED_RATIONALE = "reasoner_failed"

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)
_REPAIR_MESSAGE = (
    "Your previous reply was not a valid JSON object matching the schema. "
    "Reply again with only the JSON object and nothing else."
)


def _extract_json_text(text: str) -> str:
    m = _FENCE_RE.match(text)
    if m:
        return m.group(1)
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return stripped


def parse_reasoner_json(text: str) -> ReasonerOutput:
    """Parse provider text (optionally fenced or wrapped in prose) into a validated ReasonerOutput."""
    candidate = _extract_json_text(text)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"reasoner output is not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("reasoner output is not a JSON object")
    try:
        return ReasonerOutput.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"reasoner output failed validation: {exc}") from exc


def groq_model(model: str) -> str:
    """Groq serves open models only; a Claude or GPT-5 default left in settings maps to gpt-oss-20b."""
    if model.startswith(("claude-", "gpt-5")):
        log.info("reasoner model %r is not served by Groq; using %s", model, GROQ_DEFAULT_MODEL)
        return GROQ_DEFAULT_MODEL
    return model


def make_provider(settings: Settings) -> Provider:
    kind = settings.reasoner_provider.lower()
    if kind == "stub":
        return StubProvider()
    if kind == "anthropic":
        return AnthropicProvider(settings.reasoner_model, api_key=settings.anthropic_api_key)
    if kind == "openai":
        return OpenAIProvider(
            settings.reasoner_model, api_key=settings.openai_api_key, json_mode=settings.reasoner_json_mode
        )
    if kind == "local":
        return OpenAIProvider(
            settings.reasoner_model,
            base_url=settings.local_llm_base_url,
            api_key=settings.openai_api_key,
            name="local",
            json_mode=settings.reasoner_json_mode,
        )
    if kind == "groq":
        return GroqProvider(
            groq_model(settings.reasoner_model),
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
            json_mode=settings.reasoner_json_mode,
            reasoning_effort=settings.reasoner_reasoning_effort or "low",
            rpm=settings.groq_rpm,
        )
    raise ValueError(f"unknown reasoner provider: {settings.reasoner_provider!r}")


def failed_output(provider: Provider | None = None, policy_version: str | None = None) -> ReasonerOutput:
    return ReasonerOutput(
        violation=False,
        category="none",
        target=[],
        severity=0,
        policy_clause="none",
        rationale=FAILED_RATIONALE,
        confidence=0.0,
        provider=getattr(provider, "name", None),
        model=getattr(provider, "model", None),
        policy_version=policy_version,
    )


class PolicyReasoner:
    """Judges one post against the loaded policy through an LLM provider."""

    def __init__(self, settings: Settings, provider: Provider | None = None):
        self.settings = settings
        self.provider: Provider = provider if provider is not None else make_provider(settings)
        self.policy_text, self.policy_version = load_policy(settings.policy_path)
        self.valid_clauses = policy_clause_ids(self.policy_text)

    def _validate_clause(self, out: ReasonerOutput) -> None:
        if out.policy_clause not in self.valid_clauses:
            raise ValueError(f"unknown policy clause {out.policy_clause!r}")

    def judge(
        self,
        post: PostRecord,
        score: ScoreRecord | None,
        parent_text: str | None = None,
        thread_summary: str | None = None,
    ) -> ReasonerOutput:
        system, messages = build_messages(self.policy_text, post, parent_text, thread_summary, score)
        messages: list[Message] = list(messages)
        attempts = max(0, int(self.settings.reasoner_retries)) + 1
        started = time.perf_counter()
        total_in = 0
        total_out = 0
        last_error: str = ""

        for attempt in range(attempts):
            try:
                raw, usage = self.provider.complete(system, messages, self.settings.reasoner_timeout_s)
            except Exception as exc:  # provider/network failure: back off, then retry
                last_error = f"provider error: {exc}"
                log.warning("reasoner attempt %d/%d failed: %s", attempt + 1, attempts, last_error)
                if attempt + 1 < attempts:
                    delay = float(self.settings.reasoner_backoff_s) * (2**attempt)
                    if delay > 0:
                        time.sleep(delay)
                continue
            total_in += int(usage.get("input_tokens", 0) or 0)
            total_out += int(usage.get("output_tokens", 0) or 0)
            try:
                out = parse_reasoner_json(raw)
                self._validate_clause(out)
            except ValueError as exc:
                last_error = str(exc)
                log.warning("reasoner attempt %d/%d invalid: %s", attempt + 1, attempts, last_error)
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw or "(empty)"},
                    {"role": "user", "content": _REPAIR_MESSAGE},
                ]
                continue
            return out.model_copy(
                update={
                    "provider": self.provider.name,
                    "model": self.provider.model,
                    "policy_version": self.policy_version,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                }
            )

        log.error("reasoner failed for post %s after %d attempts: %s", post.post_id, attempts, last_error)
        out = failed_output(self.provider, self.policy_version)
        return out.model_copy(
            update={
                "input_tokens": total_in,
                "output_tokens": total_out,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        )


__all__ = [
    "FAILED_RATIONALE",
    "PolicyReasoner",
    "failed_output",
    "groq_model",
    "make_provider",
    "parse_reasoner_json",
]
