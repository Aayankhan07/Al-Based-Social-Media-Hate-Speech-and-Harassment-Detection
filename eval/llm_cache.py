"""Disk-cached, resumable batch calls to the Policy reasoner for evaluation.

Free-tier LLM quotas (Groq: about 1,000 requests a day) mean an evaluation can take several
sessions, so every reasoner answer is appended to a JSONL file under
``reports/reasoner_cache/`` as soon as it arrives. The cache key is
``(provider, model, policy version, sha256(text))``: one file per provider, model and policy
version, one line per text. Raw post text is never written to the cache, only its hash.

Answers are produced with the encoder scores left out of the prompt (``score=None``), so the
same cached answer serves LLM-only evaluation, every cascade setting and every encoder.

A provider failure that retrying cannot fix soon (``ProviderStop``: daily quota exhausted,
request too large, bad key) stops the batch cleanly; re-running the command resumes from
the cache. Transient provider errors are not cached, so the item is retried next run.
Fallbacks after invalid JSON (the reasoner's own validation failed twice) are cached as the
reasoner's real outcome; ``retry_fallbacks=True`` asks again for those.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hhd.config import REPO_ROOT, Settings
from hhd.reasoner.providers import Message, Provider, ProviderStop
from hhd.reasoner.reasoner import FAILED_RATIONALE, PolicyReasoner, groq_model, parse_reasoner_json
from hhd.schemas import PostRecord, ReasonerOutput

log = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = REPO_ROOT / "reports" / "reasoner_cache"
DEFAULT_PRICING_PATH = REPO_ROOT / "config" / "pricing.yaml"
CACHE_FORMAT = 1


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "x"


# ---------------------------------------------------------------------------
# Records and the JSONL cache
# ---------------------------------------------------------------------------


@dataclass
class LLMRecord:
    """One cached reasoner answer plus the bookkeeping the reports need."""

    text_sha256: str
    provider: str
    model: str
    policy_version: str
    output: ReasonerOutput
    fallback: bool
    first_attempt_valid: bool
    attempts: int
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    latency_ms: float = 0.0
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.provider, self.model, self.policy_version, self.text_sha256)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["output"] = self.output.model_dump(mode="json")
        data["format"] = CACHE_FORMAT
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> LLMRecord:
        data = dict(data)
        data.pop("format", None)
        data["output"] = ReasonerOutput.model_validate(data["output"])
        return cls(**data)


class ReasonerCache:
    """Append-only JSONL cache for one (provider, model, policy version)."""

    def __init__(
        self, provider: str, model: str, policy_version: str, cache_dir: str | Path = DEFAULT_CACHE_DIR
    ):
        self.provider, self.model, self.policy_version = provider, model, policy_version
        self.dir = Path(cache_dir)
        self.path = self.dir / f"{_safe(provider)}__{_safe(model)}__{_safe(policy_version)}.jsonl"
        self._records: dict[str, LLMRecord] = {}
        if self.path.exists():
            for line_no, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    rec = LLMRecord.from_json(json.loads(line))
                except Exception as exc:  # noqa: BLE001 - a torn last line must not lose the rest
                    log.warning("%s:%d unreadable cache line skipped (%s)", self.path, line_no, exc)
                    continue
                if (rec.provider, rec.model, rec.policy_version) == (provider, model, policy_version):
                    self._records[rec.text_sha256] = rec  # later lines win (retried fallbacks)

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, sha: str) -> bool:
        return sha in self._records

    def get(self, sha: str) -> LLMRecord | None:
        return self._records.get(sha)

    def put(self, rec: LLMRecord) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.to_json(), separators=(",", ":")) + "\n")
            fh.flush()
        self._records[rec.text_sha256] = rec


# ---------------------------------------------------------------------------
# Recording proxy around the provider
# ---------------------------------------------------------------------------


class _RecordingProvider:
    """Wraps a provider to see every raw reply, usage dict and exception of one ``judge`` call."""

    def __init__(self, inner: Provider):
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        self.reset()

    def reset(self) -> None:
        self.raws: list[str] = []
        self.usages: list[dict] = []
        self.errors: list[BaseException] = []
        self.wait_before = float(getattr(self.inner, "wait_s_total", 0.0) or 0.0)

    @property
    def waited_s(self) -> float:
        return float(getattr(self.inner, "wait_s_total", 0.0) or 0.0) - self.wait_before

    def complete(self, system: str, messages: list[Message], timeout_s: float) -> tuple[str, dict]:
        if any(isinstance(e, ProviderStop) for e in self.errors):
            # A stop already happened inside this judge call; do not spend more quota on retries.
            raise self.errors[-1]
        try:
            raw, usage = self.inner.complete(system, messages, timeout_s)
        except Exception as exc:
            self.errors.append(exc)
            raise
        self.raws.append(raw)
        self.usages.append(dict(usage))
        return raw, usage


# ---------------------------------------------------------------------------
# Building a reasoner from CLI options
# ---------------------------------------------------------------------------


def resolve_model(provider: str, model: str | None, settings: Settings) -> str:
    if model:
        return model
    if provider == "stub":
        return "stub"
    if provider == "groq":
        return groq_model(settings.reasoner_model)
    return settings.reasoner_model


def build_reasoner(
    settings: Settings,
    provider: str | None = None,
    model: str | None = None,
    *,
    rpm: float | None = None,
    json_mode: bool | None = None,
    reasoning_effort: str | None = None,
    provider_obj: Provider | None = None,
) -> PolicyReasoner:
    """A ``PolicyReasoner`` for the given provider name, overriding settings where asked."""
    kind = (provider or settings.reasoner_provider).lower()
    update: dict[str, Any] = {
        "reasoner_provider": kind,
        "reasoner_model": resolve_model(kind, model, settings),
    }
    if rpm is not None:
        update["groq_rpm"] = rpm
    if json_mode is not None:
        update["reasoner_json_mode"] = json_mode
    if reasoning_effort is not None:
        update["reasoner_reasoning_effort"] = reasoning_effort
    return PolicyReasoner(settings.model_copy(update=update), provider=provider_obj)


# ---------------------------------------------------------------------------
# Cached batch reasoner
# ---------------------------------------------------------------------------


class CachedReasoner:
    """Judges texts through a ``PolicyReasoner`` with a disk cache in front of it.

    ``judge_text`` returns ``None`` when the item could not be scored this run (provider
    stopped, transient error, or the ``max_new_calls`` budget is spent); ``stopped`` then
    explains why. Counters: ``hits``, ``new_calls``, ``errors``.
    """

    def __init__(
        self,
        reasoner: PolicyReasoner,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        max_new_calls: int | None = None,
        retry_fallbacks: bool = False,
        cache_only: bool = False,
    ):
        self.reasoner = reasoner
        self.proxy = _RecordingProvider(reasoner.provider)
        reasoner.provider = self.proxy
        self.provider_name = self.proxy.name
        self.model = self.proxy.model
        self.policy_version = reasoner.policy_version
        self.cache = ReasonerCache(self.provider_name, self.model, self.policy_version, cache_dir)
        self.max_new_calls = max_new_calls
        self.retry_fallbacks = retry_fallbacks
        self.cache_only = cache_only
        self.hits = 0
        self.new_calls = 0
        self.errors = 0
        self.stopped: str | None = None

    @property
    def label(self) -> str:
        return f"{self.provider_name}:{self.model}"

    def lookup(self, text: str) -> LLMRecord | None:
        return self.cache.get(text_sha256(text))

    def _first_attempt_valid(self) -> bool:
        if not self.proxy.raws:
            return False
        try:
            out = parse_reasoner_json(self.proxy.raws[0])
            self.reasoner._validate_clause(out)
        except ValueError:
            return False
        return True

    def judge_text(self, text: str) -> LLMRecord | None:
        sha = text_sha256(text)
        cached = self.cache.get(sha)
        if cached is not None and not (self.retry_fallbacks and cached.fallback):
            self.hits += 1
            return cached
        if self.stopped or self.cache_only:
            return cached
        if self.max_new_calls is not None and self.new_calls >= self.max_new_calls:
            self.stopped = f"--max-new-calls budget of {self.max_new_calls} spent"
            return cached
        self.new_calls += 1
        self.proxy.reset()
        post = PostRecord(post_id=f"t{sha[:12]}", platform="dataset", author_id="eval", text=text)
        out = self.reasoner.judge(post, None)
        stop = next((e for e in self.proxy.errors if isinstance(e, ProviderStop)), None)
        if stop is not None:
            self.stopped = str(stop)
            log.warning("reasoner batch stopped: %s", stop)
            return cached
        fallback = out.rationale == FAILED_RATIONALE
        if fallback and not self.proxy.raws:
            # Every attempt raised (network or server error): do not cache, retry next run.
            self.errors += 1
            return cached
        waited_ms = self.proxy.waited_s * 1000.0
        rec = LLMRecord(
            text_sha256=sha,
            provider=self.provider_name,
            model=self.model,
            policy_version=self.policy_version,
            output=out,
            fallback=fallback,
            first_attempt_valid=self._first_attempt_valid(),
            attempts=len(self.proxy.raws) + len(self.proxy.errors),
            input_tokens=sum(int(u.get("input_tokens", 0) or 0) for u in self.proxy.usages),
            output_tokens=sum(int(u.get("output_tokens", 0) or 0) for u in self.proxy.usages),
            cached_input_tokens=sum(int(u.get("cached_input_tokens", 0) or 0) for u in self.proxy.usages),
            latency_ms=max(0.0, float(out.latency_ms or 0.0) - waited_ms),
        )
        self.cache.put(rec)
        return rec

    def judge_many(self, texts: list[str], log_every: int = 25) -> dict[str, LLMRecord]:
        """Judge every distinct text; returns ``{sha256: record}`` for those that have an answer."""
        out: dict[str, LLMRecord] = {}
        seen: set[str] = set()
        for i, text in enumerate(texts, 1):
            sha = text_sha256(text)
            if sha in seen:
                continue
            seen.add(sha)
            rec = self.judge_text(text)
            if rec is not None:
                out[sha] = rec
            if log_every and i % log_every == 0:
                log.info(
                    "reasoner %s: %d/%d (new calls %d, cache hits %d)",
                    self.label,
                    i,
                    len(texts),
                    self.new_calls,
                    self.hits,
                )
            if self.stopped and not self.cache_only:
                # Keep collecting cache hits for the remaining texts, but make no more calls.
                for rest in texts[i:]:
                    r = self.cache.get(text_sha256(rest))
                    if r is not None:
                        out[r.text_sha256] = r
                break
        return out


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------


def load_price(
    provider: str, model: str, price_key: str | None = None, path: str | Path = DEFAULT_PRICING_PATH
) -> tuple[str | None, dict[str, float] | None]:
    """``(key, {"input", "output", "cached_input"?})`` from config/pricing.yaml (USD per 1M tokens).

    Lookup order: ``price_key``; ``<provider>/<model>``; ``<model>``; the model's last path
    component; ``<last component>-<provider>``. ``(None, None)`` when nothing matches.
    """
    p = Path(path)
    raw: dict[str, Any] = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}
    short = model.rsplit("/", 1)[-1]
    candidates = [price_key] if price_key else [f"{provider}/{model}", model, short, f"{short}-{provider}"]
    for key in candidates:
        row = raw.get(key) if key else None
        if isinstance(row, dict) and "input" in row:
            return key, {k: float(v) for k, v in row.items() if isinstance(v, int | float)}
    return None, None


def cost_per_1k(
    records: list[LLMRecord], price: dict[str, float] | None, n_posts: int | None = None
) -> dict[str, float]:
    """List-price and prompt-cache-aware cost per 1,000 posts over ``records``.

    ``n_posts`` (default ``len(records)``) is the denominator, so a cascade passes all posts
    while only the escalated records carry tokens.
    """
    n = len(records) if n_posts is None else n_posts
    nan = float("nan")
    if n <= 0 or price is None:
        return {"cost_per_1k": nan, "cost_per_1k_cached": nan}
    tin = sum(r.input_tokens for r in records)
    tout = sum(r.output_tokens for r in records)
    tcache = sum(r.cached_input_tokens for r in records)
    p_in, p_out = price.get("input", 0.0), price.get("output", 0.0)
    p_cached = price.get("cached_input", p_in)
    listed = (tin * p_in + tout * p_out) / 1e6
    cached = ((tin - tcache) * p_in + tcache * p_cached + tout * p_out) / 1e6
    return {"cost_per_1k": listed / (n / 1000.0), "cost_per_1k_cached": cached / (n / 1000.0)}


__all__ = [
    "DEFAULT_CACHE_DIR",
    "CachedReasoner",
    "LLMRecord",
    "ReasonerCache",
    "build_reasoner",
    "cost_per_1k",
    "load_price",
    "resolve_model",
    "text_sha256",
]
