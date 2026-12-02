"""Phase 2 reasoner evaluation: Groq provider, response cache, plausibility and the CLI.

Everything runs offline: the StubProvider, fake OpenAI-style clients and injected frames.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from eval import reasoner_eval
from eval.llm_cache import CachedReasoner, ReasonerCache, build_reasoner, cost_per_1k, load_price, text_sha256
from eval.plausibility import gold_mask, plausibility, spans_to_mask, token_prf
from hhd.config import Settings
from hhd.reasoner.prompt import OUTPUT_SCHEMA, build_messages
from hhd.reasoner.providers import (
    GROQ_DEFAULT_MODEL,
    GroqProvider,
    OpenAIProvider,
    ProviderQuotaExhausted,
    ProviderStop,
    StubProvider,
)
from hhd.reasoner.reasoner import make_provider
from hhd.schemas import PostRecord, ReasonerOutput

# ---------------------------------------------------------------------------
# Fake OpenAI-compatible client
# ---------------------------------------------------------------------------


class HTTPError(Exception):
    def __init__(self, status: int, headers: dict[str, str] | None = None):
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.response = type("Resp", (), {"headers": headers or {}, "status_code": status})()


class _Details:
    cached_tokens = 5


class _Usage:
    prompt_tokens = 10
    completion_tokens = 4
    prompt_tokens_details = _Details()


def _response(content: str) -> Any:
    msg = type("M", (), {"content": content})()
    return type("R", (), {"choices": [type("C", (), {"message": msg})()], "usage": _Usage()})()


class FakeClient:
    """``client.chat.completions.create`` returning or raising from a script."""

    def __init__(self, script: list[Any]):
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.chat = type("Chat", (), {"completions": self})()

    def create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return _response(item)


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s

    def clock(self) -> float:
        return self.now


def groq(script: list[Any], **kw: Any) -> tuple[GroqProvider, FakeClient, FakeTime]:
    client = FakeClient(script)
    t = FakeTime()
    p = GroqProvider(client=client, sleep=t.sleep, clock=t.clock, **kw)
    return p, client, t


MSG = [{"role": "user", "content": "hi"}]

# ---------------------------------------------------------------------------
# Settings and provider factory
# ---------------------------------------------------------------------------


def test_groq_key_from_either_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HHD_GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "plain")
    assert Settings(_env_file=None).groq_api_key == "plain"
    monkeypatch.setenv("HHD_GROQ_API_KEY", "prefixed")
    assert Settings(_env_file=None).groq_api_key == "prefixed"
    assert Settings(_env_file=None, groq_api_key="kw").groq_api_key == "kw"


def test_make_provider_groq_without_network() -> None:
    s = Settings(
        _env_file=None, reasoner_provider="groq", groq_api_key="k", reasoner_model="claude-haiku-5-5"
    )
    p = make_provider(s)
    assert isinstance(p, GroqProvider) and p.name == "groq"
    assert p.model == GROQ_DEFAULT_MODEL  # a Claude default is mapped to a model Groq serves
    assert p.base_url == "https://api.groq.com/openai/v1"
    assert p.reasoning_effort == "low" and p.json_mode is True
    s = Settings(
        _env_file=None,
        reasoner_provider="groq",
        groq_api_key="k",
        reasoner_model="openai/gpt-oss-safeguard-20b",
    )
    p = make_provider(s)
    assert p.model == "openai/gpt-oss-safeguard-20b" and p.rpm == 3.0


def test_groq_requires_key() -> None:
    with pytest.raises(ValueError, match="GROQ"):
        GroqProvider(api_key=None)


# ---------------------------------------------------------------------------
# OpenAI-compatible and Groq behaviour
# ---------------------------------------------------------------------------


def test_openai_provider_reports_cached_tokens_and_json_mode() -> None:
    client = FakeClient(["{}"])
    p = OpenAIProvider("m", client=client, max_completion_tokens=99, reasoning_effort="low")
    text, usage = p.complete("sys", MSG, 1)
    assert text == "{}"
    assert usage == {"input_tokens": 10, "output_tokens": 4, "cached_input_tokens": 5}
    call = client.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["max_completion_tokens"] == 99 and call["reasoning_effort"] == "low"


def test_json_mode_400_falls_back_to_plain_completion() -> None:
    client = FakeClient([HTTPError(400), "{}"])
    p = OpenAIProvider("m", client=client)
    assert p.complete("sys", MSG, 1)[0] == "{}"
    assert "response_format" in client.calls[0] and "response_format" not in client.calls[1]


def test_json_mode_can_be_disabled() -> None:
    client = FakeClient(["{}"])
    OpenAIProvider("m", client=client, json_mode=False).complete("sys", MSG, 1)
    assert "response_format" not in client.calls[0]


def test_groq_retries_429_after_retry_after() -> None:
    p, client, t = groq([HTTPError(429, {"retry-after": "7"}), "{}"], rpm=0)
    assert p.complete("sys", MSG, 1)[0] == "{}"
    assert t.sleeps == [7.0] and len(client.calls) == 2
    assert p.wait_s_total == pytest.approx(7.0)


def test_groq_429_without_header_backs_off() -> None:
    p, _, t = groq([HTTPError(429), HTTPError(429), "{}"], rpm=0)
    p.complete("sys", MSG, 1)
    assert t.sleeps == [2.0, 4.0]


def test_groq_long_retry_after_is_quota_exhausted() -> None:
    p, _, t = groq([HTTPError(429, {"retry-after": "3600"})], rpm=0, max_wait_s=120)
    with pytest.raises(ProviderQuotaExhausted):
        p.complete("sys", MSG, 1)
    assert t.sleeps == []


@pytest.mark.parametrize("status", [401, 413])
def test_groq_unfixable_errors_stop(status: int) -> None:
    p, _, _ = groq([HTTPError(status)], rpm=0)
    with pytest.raises(ProviderStop):
        p.complete("sys", MSG, 1)


def test_groq_paces_requests_by_rpm() -> None:
    p, _, t = groq(["{}", "{}", "{}"], rpm=30)  # one request every 2 s
    for _ in range(3):
        p.complete("sys", MSG, 1)
    assert t.sleeps == [pytest.approx(2.0), pytest.approx(2.0)]


# ---------------------------------------------------------------------------
# Schema, prompt and stub: optional spans
# ---------------------------------------------------------------------------


def test_spans_are_optional_in_schema_and_model() -> None:
    assert "spans" in OUTPUT_SCHEMA["properties"] and "spans" not in OUTPUT_SCHEMA["required"]
    old = {
        "violation": False,
        "category": "none",
        "target": [],
        "severity": 0,
        "policy_clause": "none",
        "rationale": "x",
        "confidence": 0.5,
    }
    assert ReasonerOutput.model_validate(old).spans == []
    assert ReasonerOutput.model_validate({**old, "spans": ["a b"]}).spans == ["a b"]


def test_stub_quotes_marker_spans() -> None:
    raw, _ = StubProvider().complete("s", [{"role": "user", "content": "you [insult] and [hate]"}], 1)
    assert json.loads(raw)["spans"] == ["[insult]", "[hate]"]


def test_build_messages_without_scores() -> None:
    post = PostRecord(post_id="p", platform="dataset", author_id="a", text="hello")
    system, messages = build_messages("POLICY", post, None, None, None)
    user = messages[-1]["content"]
    assert "not provided" in user and "hate3" not in user
    assert "`spans`" in system


# ---------------------------------------------------------------------------
# Plausibility
# ---------------------------------------------------------------------------


def test_gold_mask_majority_and_empty() -> None:
    assert gold_mask([[1, 0, 1], [1, 0, 0]], 3) == [1, 0, 1]
    assert gold_mask([[1, 0, 0], [0, 0, 0], [0, 0, 0]], 3) is None
    assert gold_mask([], 3) is None


def test_spans_to_mask_token_and_substring_matches() -> None:
    tokens = ["<user>", "those", "Idiots", "should", "leave", "now"]
    mask, found = spans_to_mask(["those idiots!", "shoul", "absent"], tokens)
    assert mask == [0, 1, 1, 1, 0, 0] and found == 2


def test_plausibility_perfect_and_miss() -> None:
    tokens = ["a", "b", "c", "d"]
    perfect = plausibility([(tokens, [0, 1, 1, 0], ["b c"])])
    assert perfect["token_f1"] == pytest.approx(1.0) and perfect["iou_f1"] == pytest.approx(1.0)
    miss = plausibility([(tokens, [0, 1, 1, 0], [])])
    assert miss["token_f1"] == 0.0 and miss["iou_f1"] == 0.0 and miss["span_coverage"] == 0.0
    partial = plausibility([(tokens, [0, 1, 1, 1], ["b"])])  # IoU 1/3 < 0.5
    assert partial["iou_f1"] == 0.0 and partial["token_precision"] == pytest.approx(1.0)
    assert token_prf([1, 1, 0, 0], [0, 1, 1, 0]) == (0.5, 0.5, 0.5)


# ---------------------------------------------------------------------------
# Cache and cached reasoner
# ---------------------------------------------------------------------------


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, reasoner_provider="stub", reasoner_retries=1, reasoner_backoff_s=0)


class CountingStub(StubProvider):
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, messages: list[dict[str, str]], timeout_s: float) -> tuple[str, dict]:
        self.calls += 1
        return super().complete(system, messages, timeout_s)


def test_cache_is_resumable_and_stores_no_text(settings: Settings, tmp_path: Path) -> None:
    stub = CountingStub()
    cr = CachedReasoner(build_reasoner(settings, provider_obj=stub), cache_dir=tmp_path)
    texts = ["you [hate] [group:religion]", "lovely day", "lovely day"]
    out = cr.judge_many(texts)
    assert len(out) == 2 and stub.calls == 2 and cr.new_calls == 2
    content = cr.cache.path.read_text(encoding="utf-8")
    assert "lovely day" not in content and text_sha256("lovely day") in content

    stub2 = CountingStub()
    cr2 = CachedReasoner(build_reasoner(settings, provider_obj=stub2), cache_dir=tmp_path)
    out2 = cr2.judge_many(texts)
    assert stub2.calls == 0 and cr2.hits == 2
    rec = out2[text_sha256(texts[0])]
    assert rec.output.category == "hate" and rec.first_attempt_valid and not rec.fallback
    assert rec.input_tokens > 0 and rec.policy_version == "policy-1.0.0"


def test_cache_key_includes_provider_model_policy(tmp_path: Path) -> None:
    a = ReasonerCache("groq", "openai/gpt-oss-20b", "policy-1.0.0", tmp_path)
    b = ReasonerCache("groq", "openai/gpt-oss-20b", "policy-1.1.0", tmp_path)
    assert a.path != b.path and "openai_gpt-oss-20b" in a.path.name


class ScriptProvider:
    name = "script"
    model = "m"

    def __init__(self, script: list[Any]):
        self.script = list(script)

    def complete(self, system: str, messages: list[dict[str, str]], timeout_s: float) -> tuple[str, dict]:
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item, {"input_tokens": 3, "output_tokens": 2}


VALID = json.dumps(
    {
        "violation": False,
        "category": "none",
        "target": [],
        "severity": 0,
        "policy_clause": "none",
        "rationale": "ok",
        "confidence": 0.8,
    }
)


def test_invalid_then_valid_counts_as_invalid_json(settings: Settings, tmp_path: Path) -> None:
    cr = CachedReasoner(
        build_reasoner(settings, provider_obj=ScriptProvider(["not json", VALID])), cache_dir=tmp_path
    )
    rec = cr.judge_text("x")
    assert rec is not None and not rec.first_attempt_valid and not rec.fallback and rec.attempts == 2
    assert rec.input_tokens == 6


def test_fallback_is_cached_but_errors_are_not(settings: Settings, tmp_path: Path) -> None:
    cr = CachedReasoner(
        build_reasoner(settings, provider_obj=ScriptProvider(["bad", "bad"])), cache_dir=tmp_path
    )
    rec = cr.judge_text("x")
    assert rec is not None and rec.fallback and text_sha256("x") in cr.cache

    cr = CachedReasoner(
        build_reasoner(settings, provider_obj=ScriptProvider([RuntimeError("net"), RuntimeError("net")])),
        cache_dir=tmp_path / "b",
    )
    assert cr.judge_text("y") is None and cr.errors == 1 and len(cr.cache) == 0


def test_provider_stop_halts_batch(settings: Settings, tmp_path: Path) -> None:
    provider = ScriptProvider([VALID, ProviderQuotaExhausted("daily quota")])
    cr = CachedReasoner(build_reasoner(settings, provider_obj=provider), cache_dir=tmp_path)
    out = cr.judge_many(["a", "b", "c"])
    assert len(out) == 1 and cr.stopped and "daily quota" in cr.stopped
    assert len(cr.cache) == 1 and provider.script == []


def test_max_new_calls_budget(settings: Settings, tmp_path: Path) -> None:
    cr = CachedReasoner(
        build_reasoner(settings, provider_obj=StubProvider()), cache_dir=tmp_path, max_new_calls=2
    )
    out = cr.judge_many(["a", "b", "c", "d"])
    assert len(out) == 2 and "budget" in (cr.stopped or "")


def test_cache_only_never_calls(settings: Settings, tmp_path: Path) -> None:
    stub = CountingStub()
    cr = CachedReasoner(build_reasoner(settings, provider_obj=stub), cache_dir=tmp_path, cache_only=True)
    assert cr.judge_text("a") is None and stub.calls == 0


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------


def test_load_price_rows() -> None:
    key, price = load_price("groq", "openai/gpt-oss-safeguard-20b")
    assert key == "groq/openai/gpt-oss-safeguard-20b"
    assert price == {"input": 0.17, "output": 0.36, "cached_input": 0.09}
    assert load_price("stub", "stub")[1] == {"input": 0.0, "output": 0.0}
    assert load_price("x", "unknown-model") == (None, None)
    assert load_price("stub", "stub", price_key="claude-haiku-5-5")[1] == {"input": 0.10, "output": 0.50}


# ---------------------------------------------------------------------------
# Evaluation end to end on injected frames
# ---------------------------------------------------------------------------


def synthetic_frames() -> dict[str, pd.DataFrame]:
    hx_rows = [
        {"id": f"h{i}", "post_tokens": toks.split(), "annotators": {"label": labels}, "rationales": rats}
        for i, (toks, labels, rats) in enumerate(
            [
                ("they [hate] [group:religion] people", [0, 0, 0], [[0, 1, 0, 0], [0, 1, 1, 0]]),
                ("you [insult] fool", [2, 2, 1], [[0, 1, 0], [0, 1, 0]]),
                ("what a lovely day", [1, 1, 1], []),
                ("nice weather here", [1, 1, 2], []),
            ]
        )
    ]
    hx = reasoner_eval.hatexplain_rationale_frame(hx_rows)
    hc = pd.DataFrame(
        {
            "text": [
                "[hate] [group:religion] out",
                "[counter] saying [hate] is wrong",
                "I love [group:religion] people",
                "[hate] all of them",
            ],
            "label": [1, 0, 0, 1],
            "functionality": ["derog", "counter_quote", "ident_neutral", "derog"],
        }
    )
    ol = pd.DataFrame(
        {"text": ["[insult] idiot", "good morning", "[threat] watch out", "see you"], "label": [1, 0, 1, 0]}
    )
    return {"hatexplain": hx, "hatecheck": hc, "olid": ol}


def test_build_sample_is_seeded_and_split() -> None:
    frames = synthetic_frames()
    a = reasoner_eval.build_sample(7, seed=1, frames=frames)
    b = reasoner_eval.build_sample(7, seed=1, frames=frames)
    assert [len(df) for df in a.values()] == [3, 2, 2]
    for name in a:
        assert a[name]["text"].tolist() == b[name]["text"].tolist()
        assert {"y", "sha"} <= set(a[name].columns)


def test_evaluate_and_report(settings: Settings, tmp_path: Path) -> None:
    sample = reasoner_eval.build_sample(12, frames=synthetic_frames())
    cr = CachedReasoner(build_reasoner(settings, provider="stub"), cache_dir=tmp_path / "cache")
    res = reasoner_eval.evaluate(
        sample, cr, price_key="groq/openai/gpt-oss-20b", meta={"date": "d", "seed": 0, "n": 12}
    )
    assert res.per_set["hatecheck"]["accuracy"] == pytest.approx(1.0)
    assert res.per_set["olid"]["macro_f1"] == pytest.approx(1.0)
    assert res.per_set["hatexplain"]["macro_f1"] == pytest.approx(1.0)
    assert res.overall["invalid_json_rate"] == 0.0 and res.overall["fallback_rate"] == 0.0
    assert res.overall["cost_per_1k"] > 0  # stub tokens priced at the Groq row
    # Stub quotes "[hate]" and "[insult]"; gold rationales cover them.
    assert res.plausibility["n"] == 2 and res.plausibility["token_recall"] > 0.5
    md, js = reasoner_eval.write_report(res, tmp_path / "out")
    assert "Explanation plausibility" in md.read_text(encoding="utf-8")
    assert json.loads(js.read_text(encoding="utf-8"))["meta"]["provider"] == "stub"


def test_cli_runs_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frames = synthetic_frames()
    monkeypatch.setattr(reasoner_eval, "SAMPLE_LOADERS", {k: (lambda k=k: frames[k]) for k in frames})
    monkeypatch.setenv("HHD_REASONER_PROVIDER", "stub")
    argv = [
        "--provider",
        "stub",
        "--n",
        "9",
        "--no-mlflow",
        "--cache-dir",
        str(tmp_path / "c"),
        "--out-dir",
        str(tmp_path / "o"),
    ]
    assert reasoner_eval.main(argv) == 0
    assert "Reasoner evaluation: stub stub" in capsys.readouterr().out
    assert list((tmp_path / "o").glob("reasoner-eval-stub-stub-*.md"))
    # Second run is served entirely from the cache.
    assert reasoner_eval.main(argv) == 0
    assert "New calls this run 0" in capsys.readouterr().out


def test_cost_per_1k_cached_variant() -> None:
    from eval.llm_cache import LLMRecord

    out = ReasonerOutput(
        violation=False, category="none", severity=0, policy_clause="none", rationale="r", confidence=1
    )
    rec = LLMRecord(
        "s",
        "groq",
        "m",
        "p",
        out,
        False,
        True,
        1,
        input_tokens=1000,
        output_tokens=100,
        cached_input_tokens=800,
    )
    c = cost_per_1k([rec], {"input": 1.0, "output": 2.0, "cached_input": 0.5})
    assert c["cost_per_1k"] == pytest.approx((1000 * 1.0 + 100 * 2.0) / 1e6 * 1000)
    assert c["cost_per_1k_cached"] == pytest.approx((200 * 1.0 + 800 * 0.5 + 100 * 2.0) / 1e6 * 1000)
