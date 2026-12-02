"""Latency and cost measurement for Gate 6 (docs/07-evaluation-plan.md, "Cost and latency measurement").

Latency is wall-clock at the scorer boundary with batch size 1, after warm-up
requests, reported as p50 and p95. Cost per 1,000 posts follows the plan's formula
``(input_tokens * p_in + output_tokens * p_out) / 1e6 / (N / 1000)`` plus amortised
compute, with prices read from ``config/pricing.yaml`` (USD per 1M tokens).
"""

from __future__ import annotations

import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hhd.config import REPO_ROOT
from hhd.schemas import Scorer

DEFAULT_PRICING_PATH = REPO_ROOT / "config" / "pricing.yaml"
ENCODER_PRICE_KEY = "encoder_cpu"

# Planning assumption from the notes, checked against measured provider usage when available.
DEFAULT_INPUT_TOKENS_PER_POST = 300
DEFAULT_OUTPUT_TOKENS_PER_POST = 30

P95_TARGET_MS = 50.0
ESCALATION_TARGET = 0.40


def load_pricing(path: str | Path | None = None) -> dict[str, dict[str, float]]:
    """``{model_key: {"input": usd_per_1m, "output": usd_per_1m}}``; missing file gives ``{}``."""
    p = Path(path) if path else DEFAULT_PRICING_PATH
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out: dict[str, dict[str, float]] = {}
    for key, val in raw.items():
        if isinstance(val, dict):
            out[str(key)] = {"input": float(val.get("input", 0.0)), "output": float(val.get("output", 0.0))}
    return out


def cost_per_1k(
    input_tokens: float,
    output_tokens: float,
    price: dict[str, float] | None,
    n_posts: int,
    compute_usd: float = 0.0,
) -> float:
    """Token cost of ``n_posts`` scaled to 1,000 posts, plus amortised compute per 1,000 posts."""
    if n_posts <= 0:
        return float("nan")
    p_in = float((price or {}).get("input", 0.0))
    p_out = float((price or {}).get("output", 0.0))
    token_cost = (input_tokens * p_in + output_tokens * p_out) / 1e6
    return token_cost / (n_posts / 1000.0) + compute_usd / (n_posts / 1000.0)


def cascade_cost_per_1k(encoder_cost: float, escalation_rate: float, reasoner_cost: float) -> float:
    """Cost of a cascade equals encoder cost plus escalation rate times reasoner cost."""
    return encoder_cost + escalation_rate * reasoner_cost


def _percentiles(samples_ms: Sequence[float]) -> tuple[float, float, float]:
    if not samples_ms:
        return (float("nan"), float("nan"), float("nan"))
    arr = np.asarray(samples_ms, dtype=float)
    return (float(np.median(arr)), float(np.percentile(arr, 95)), float(arr.mean()))


def measure(
    scorer: Scorer,
    texts: Sequence[str],
    n: int = 200,
    *,
    warmup: int = 10,
    pricing: dict[str, dict[str, float]] | None = None,
    pricing_path: str | Path | None = None,
    price_key: str = ENCODER_PRICE_KEY,
    input_tokens_per_post: float = DEFAULT_INPUT_TOKENS_PER_POST,
    output_tokens_per_post: float = DEFAULT_OUTPUT_TOKENS_PER_POST,
    compute_usd_per_1k: float = 0.0,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Measure one scorer: ``{median_ms, p95_ms, mean_ms, throughput_per_s, cost_per_1k, n, ...}``.

    ``n`` single-text calls are timed after ``warmup`` untimed ones (texts cycle when the
    sample is shorter than ``n``). Throughput is measured separately with ``batch_size``.
    """
    items = list(texts)
    if not items:
        raise ValueError("measure needs at least one text")
    if n <= 0:
        raise ValueError("n must be positive")
    prices = pricing if pricing is not None else load_pricing(pricing_path)
    price = prices.get(price_key)

    for i in range(warmup):
        scorer.score_texts([items[i % len(items)]])

    samples: list[float] = []
    for i in range(n):
        t0 = time.perf_counter()
        scorer.score_texts([items[i % len(items)]])
        samples.append((time.perf_counter() - t0) * 1000.0)
    median_ms, p95_ms, mean_ms = _percentiles(samples)

    batch = [items[i % len(items)] for i in range(batch_size)]
    t0 = time.perf_counter()
    scorer.score_texts(batch)
    batch_s = time.perf_counter() - t0
    throughput = (len(batch) / batch_s) if batch_s > 0 else float("inf")

    total_in = input_tokens_per_post * n
    total_out = output_tokens_per_post * n
    cost = cost_per_1k(total_in, total_out, price, n, compute_usd=compute_usd_per_1k * n / 1000.0)
    return {
        "n": n,
        "warmup": warmup,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "mean_ms": mean_ms,
        "throughput_per_s": throughput,
        "batch_size": batch_size,
        "cost_per_1k": cost,
        "price_key": price_key,
        "price": price,
        "input_tokens_per_post": input_tokens_per_post,
        "output_tokens_per_post": output_tokens_per_post,
        "model_version": getattr(scorer, "model_version", "unknown"),
        "hardware": hardware_info(),
    }


def hardware_info() -> dict[str, str]:
    """CPU model and runtime versions, logged with every run as the plan requires."""
    info = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
    }
    for mod in ("torch", "onnxruntime", "transformers"):
        try:
            info[mod] = str(__import__(mod).__version__)
        except Exception:  # noqa: BLE001 - optional runtime
            continue
    return info


__all__ = [
    "DEFAULT_PRICING_PATH",
    "ESCALATION_TARGET",
    "P95_TARGET_MS",
    "cascade_cost_per_1k",
    "cost_per_1k",
    "hardware_info",
    "load_pricing",
    "measure",
]
