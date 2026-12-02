"""Tests for the policy reasoner: prompt building, providers, parsing, retry and fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hhd.config import REPO_ROOT, Settings
from hhd.reasoner.prompt import OUTPUT_SCHEMA, build_messages, load_policy, parse_policy_version
from hhd.reasoner.providers import AnthropicProvider, OpenAIProvider, StubProvider
from hhd.reasoner.reasoner import FAILED_RATIONALE, PolicyReasoner, make_provider, parse_reasoner_json
from hhd.schemas import PostRecord, ReasonerOutput
from hhd.testing import FakeScorer

POLICY_PATH = REPO_ROOT / "policy" / "policy.md"


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, reasoner_provider="stub", reasoner_retries=2)


@pytest.fixture
def scorer() -> FakeScorer:
    return FakeScorer()


def make_post(text: str, **kw: object) -> PostRecord:
    return PostRecord(post_id="p1", platform="bluesky", author_id="a1", text=text, text_norm=text.lower(), **kw)


# ---------------------------------------------------------------------------
# Policy loading and version parsing
# ---------------------------------------------------------------------------


def test_parse_policy_version_from_header() -> None:
    assert parse_policy_version("# Moderation policy v1.0\n\n**Status:** Draft") == "policy-1.0.0"
    assert parse_policy_version("# Moderation policy v2.3\n") == "policy-2.3.0"


def test_parse_policy_version_from_status_line() -> None:
    assert parse_policy_version("# Something\n**Status:** Released v1.4.2\n") == "policy-1.4.2"


def test_parse_policy_version_default() -> None:
    assert parse_policy_version("no version here") == "policy-1.0.0"


def test_load_policy_reads_file() -> None:
    text, version = load_policy(POLICY_PATH)
    assert "H1" in text and "## 9. Decision procedure" in text
    assert version == "policy-1.0.0"


def test_load_policy_accepts_str_path() -> None:
    text, _ = load_policy(str(POLICY_PATH))
    assert text


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def test_build_messages_embeds_policy_schema_and_post(scorer: FakeScorer) -> None:
    policy = "POLICY BODY H1 R1 E1"
    post = make_post("Hello [insult] there", reply_parent="at://x/y")
    score = scorer.score_texts([post.text])[0]
    system, messages = build_messages(policy, post, "parent says hi", "3 replies, 1 flagged", score)

    assert policy in system
    assert "section 9" in system.lower() or "decision procedure" in system.lower()
    assert "only json" in system.lower() or "only the json" in system.lower()
    assert '"policy_clause"' in system  # schema embedded
    assert "exactly one clause" in system.lower() or "one clause" in system.lower()

    assert isinstance(messages, list) and messages[-1]["role"] == "user"
    user = messages[-1]["content"]
    assert "Hello [insult] there" in user  # raw
    assert "hello [insult] there" in user  # normalised
    assert "parent says hi" in user
    assert "3 replies, 1 flagged" in user
    assert "insult" in user and "0.95" in user  # fast-tier hint
    assert "fast_tier" in user or "fast-tier" in user.lower()


def test_build_messages_without_context(scorer: FakeScorer) -> None:
    post = make_post("plain text")
    score = scorer.score_texts([post.text])[0]
    system, messages = build_messages("P", post, None, None, score)
    user = messages[-1]["content"]
    assert "parent" in user.lower()
    assert "unavailable" in user.lower() or "none" in user.lower()
    assert system


def test_build_messages_is_pure(scorer: FakeScorer) -> None:
    post = make_post("x [hate]")
    score = scorer.score_texts([post.text])[0]
    a = build_messages("P", post, None, None, score)
    b = build_messages("P", post, None, None, score)
    assert a == b


def test_schema_json_matches_constant() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "hhd" / "reasoner" / "schema.json"
    assert json.loads(path.read_text(encoding="utf-8")) == OUTPUT_SCHEMA
    assert set(OUTPUT_SCHEMA["required"]) == {
        "violation",
        "category",
        "target",
        "severity",
        "policy_clause",
        "rationale",
        "confidence",
    }


# ---------------------------------------------------------------------------
# Stub provider
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "violation", "category", "clause", "severity"),
    [
        ("you [hate] [group]", True, "hate", "H2", 2),
        ("[insult] you fool", True, "harassment", "R1", 2),
        ("[threat] watch yourself", True, "harassment", "R2", 3),
        ("[sexual] send pics", True, "harassment", "R3", 2),
        ("[identity] go back", True, "harassment", "R4", 2),
        ("[counter] people saying [hate] should be ashamed", False, "none", "E1", 0),
        ("[reclaimed] proud and loud", False, "none", "E2", 0),
        ("[quote] reporting this: '[hate]'", False, "none", "E3", 0),
        ("what a lovely day", False, "none", "none", 0),
    ],
)
def test_stub_provider_rules(text: str, violation: bool, category: str, clause: str, severity: int) -> None:
    provider = StubProvider()
    raw, usage = provider.complete("sys", [{"role": "user", "content": f"POST_RAW:\n{text}\n"}], timeout_s=1)
    out = ReasonerOutput.model_validate(json.loads(raw))
    assert out.violation is violation
    assert out.category == category
    assert out.policy_clause == clause
    assert out.severity == severity
    assert out.confidence == pytest.approx(0.9)
    assert set(usage) >= {"input_tokens", "output_tokens"}


def test_stub_provider_threat_outranks_insult() -> None:
    raw, _ = StubProvider().complete("s", [{"role": "user", "content": "[insult] and [threat]"}], 1)
    assert json.loads(raw)["policy_clause"] == "R2"


def test_stub_provider_uses_group_marker_for_target() -> None:
    raw, _ = StubProvider().complete("s", [{"role": "user", "content": "[hate] [group:religion]"}], 1)
    assert json.loads(raw)["target"] == ["religion"]


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

VALID = {
    "violation": True,
    "category": "hate",
    "target": ["religion"],
    "severity": 2,
    "policy_clause": "H2",
    "rationale": "slur at group",
    "confidence": 0.8,
}


def test_parse_strips_code_fences() -> None:
    text = "```json\n" + json.dumps(VALID) + "\n```"
    assert parse_reasoner_json(text).policy_clause == "H2"


def test_parse_extracts_object_from_prose() -> None:
    text = "Here is the result: " + json.dumps(VALID) + " Thanks."
    assert parse_reasoner_json(text).category == "hate"


def test_parse_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        parse_reasoner_json("not json at all")
    with pytest.raises(ValueError):
        parse_reasoner_json(json.dumps({**VALID, "severity": 9}))


# ---------------------------------------------------------------------------
# PolicyReasoner: judge, retry, fallback, envelope
# ---------------------------------------------------------------------------


class SequenceProvider:
    """Returns scripted replies in order; records the calls it received."""

    name = "sequence"
    model = "seq-1"

    def __init__(self, replies: list[str | Exception]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def complete(self, system: str, messages: list[dict], timeout_s: float) -> tuple[str, dict]:
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, {"input_tokens": 10, "output_tokens": 5}


def test_judge_with_stub_provider(settings: Settings, scorer: FakeScorer) -> None:
    post = make_post("[hate] [group:religion] vermin")
    score = scorer.score_texts([post.text])[0]
    out = PolicyReasoner(settings).judge(post, score)
    assert out.violation and out.category == "hate" and out.policy_clause == "H2"
    assert out.provider == "stub"
    assert out.policy_version == "policy-1.0.0"
    assert out.latency_ms is not None and out.latency_ms >= 0
    assert out.input_tokens is not None


def test_judge_retries_on_invalid_then_valid(settings: Settings, scorer: FakeScorer) -> None:
    fenced = "```json\n" + json.dumps(VALID) + "\n```"
    provider = SequenceProvider(["garbage {{", fenced])
    post = make_post("x")
    score = scorer.score_texts([post.text])[0]
    out = PolicyReasoner(settings, provider=provider).judge(post, score)
    assert out.policy_clause == "H2"
    assert out.provider == "sequence" and out.model == "seq-1"
    assert len(provider.calls) == 2
    # the retry carries a repair instruction
    assert any("json" in m["content"].lower() for m in provider.calls[1] if m["role"] == "user")


def test_judge_retries_on_provider_exception(settings: Settings, scorer: FakeScorer) -> None:
    provider = SequenceProvider([RuntimeError("timeout"), json.dumps(VALID)])
    post = make_post("x")
    score = scorer.score_texts([post.text])[0]
    out = PolicyReasoner(settings, provider=provider).judge(post, score)
    assert out.policy_clause == "H2"


def test_judge_backs_off_exponentially_on_provider_errors(
    scorer: FakeScorer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hhd.reasoner.reasoner as reasoner_mod

    sleeps: list[float] = []
    monkeypatch.setattr(reasoner_mod.time, "sleep", sleeps.append)
    s = Settings(_env_file=None, reasoner_provider="stub", reasoner_retries=2, reasoner_backoff_s=0.5)
    provider = SequenceProvider([RuntimeError("a"), RuntimeError("b"), RuntimeError("c")])
    post = make_post("x")
    out = PolicyReasoner(s, provider=provider).judge(post, scorer.score_texts([post.text])[0])
    assert out.rationale == FAILED_RATIONALE
    assert sleeps == [0.5, 1.0]  # no sleep after the final attempt


def test_judge_falls_back_after_all_retries(settings: Settings, scorer: FakeScorer) -> None:
    provider = SequenceProvider(["bad", "bad", "bad", "bad"])
    post = make_post("x")
    score = scorer.score_texts([post.text])[0]
    out = PolicyReasoner(settings, provider=provider).judge(post, score)
    assert out.violation is False
    assert out.category == "none"
    assert out.policy_clause == "none"
    assert out.rationale == FAILED_RATIONALE == "reasoner_failed"
    assert out.confidence == 0.0
    assert len(provider.calls) == settings.reasoner_retries + 1


def test_judge_rejects_unknown_clause(settings: Settings, scorer: FakeScorer) -> None:
    bad = json.dumps({**VALID, "policy_clause": "Z9"})
    provider = SequenceProvider([bad, json.dumps(VALID)])
    post = make_post("x")
    score = scorer.score_texts([post.text])[0]
    out = PolicyReasoner(settings, provider=provider).judge(post, score)
    assert out.policy_clause == "H2"
    assert len(provider.calls) == 2


def test_judge_passes_context(settings: Settings, scorer: FakeScorer) -> None:
    provider = SequenceProvider([json.dumps(VALID)])
    post = make_post("x", reply_parent="at://parent")
    score = scorer.score_texts([post.text])[0]
    PolicyReasoner(settings, provider=provider).judge(post, score, parent_text="PARENT TEXT", thread_summary="SUM")
    user = provider.calls[0][-1]["content"]
    assert "PARENT TEXT" in user and "SUM" in user


# ---------------------------------------------------------------------------
# Provider construction (no network)
# ---------------------------------------------------------------------------


def test_make_provider_stub(settings: Settings) -> None:
    assert isinstance(make_provider(settings), StubProvider)


def test_make_provider_anthropic_and_openai_do_not_call_network() -> None:
    s = Settings(_env_file=None, reasoner_provider="anthropic", anthropic_api_key="k", reasoner_model="m")
    p = make_provider(s)
    assert isinstance(p, AnthropicProvider) and p.model == "m" and p.name == "anthropic"

    s = Settings(_env_file=None, reasoner_provider="openai", openai_api_key="k", reasoner_model="gpt")
    p = make_provider(s)
    assert isinstance(p, OpenAIProvider) and p.name == "openai"

    s = Settings(_env_file=None, reasoner_provider="local", local_llm_base_url="http://localhost:1234/v1")
    p = make_provider(s)
    assert isinstance(p, OpenAIProvider) and p.name == "local" and p.base_url == "http://localhost:1234/v1"


def test_make_provider_unknown_raises() -> None:
    with pytest.raises(ValueError):
        make_provider(Settings(_env_file=None, reasoner_provider="nope"))


class _Usage:
    def __init__(self) -> None:
        self.input_tokens = 7
        self.output_tokens = 3
        self.prompt_tokens = 7
        self.completion_tokens = 3


def test_anthropic_provider_parses_response_with_fake_client() -> None:
    class FakeMessages:
        def create(self, **kw: object) -> object:
            assert kw["temperature"] == 0
            assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}  # type: ignore[index]
            return type("R", (), {"content": [type("B", (), {"text": "{}"})()], "usage": _Usage()})()

    class FakeClient:
        messages = FakeMessages()

    p = AnthropicProvider("m", api_key="k", client=FakeClient())
    text, usage = p.complete("sys", [{"role": "user", "content": "hi"}], timeout_s=1)
    assert text == "{}" and usage == {"input_tokens": 7, "output_tokens": 3}


def test_openai_provider_parses_response_with_fake_client() -> None:
    class FakeCompletions:
        def create(self, **kw: object) -> object:
            assert kw["messages"][0]["role"] == "system"  # type: ignore[index]
            assert kw["response_format"] == {"type": "json_object"}
            msg = type("M", (), {"content": "{}"})()
            choice = type("C", (), {"message": msg})()
            return type("R", (), {"choices": [choice], "usage": _Usage()})()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    p = OpenAIProvider("m", api_key="k", client=FakeClient())
    text, usage = p.complete("sys", [{"role": "user", "content": "hi"}], timeout_s=1)
    assert text == "{}" and usage == {"input_tokens": 7, "output_tokens": 3}
