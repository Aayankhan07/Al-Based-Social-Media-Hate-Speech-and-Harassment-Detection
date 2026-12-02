# Cascade ablation: fake-0.0.1 + stub stub

Date 2026-12-02; policy policy-1.0.0; seed 0; 300 posts (hatexplain, hatecheck, olid). New LLM calls this run 0, cache hits 300. LLM prices from `config/pricing.yaml` row `stub/stub`.

Macro-F1 is the mean of per-dataset macro-F1 (HateXplain 3-class, HateCheck hateful vs not, OLID offensive vs not). Recovered = share of the encoder-to-LLM macro-F1 gap the configuration closes. Latency per post: encoder measured at batch size 1, plus the recorded LLM latency for escalated posts.

| Configuration | Escalation | Macro-F1 | hatexplain | hatecheck | olid | Accuracy | Recovered | Of LLM-only | $ per 1k | $ per 1k (cached) | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| encoder-only | 0% | 0.268 | 0.194 | 0.194 | 0.415 | 0.453 | n/a | 100% | 0.0000 | 0.0000 | 0.0 | 0.0 |
| cascade config (0.30-0.92) | 0% | 0.268 | 0.194 | 0.194 | 0.415 | 0.453 | n/a | 100% | 0.0000 | 0.0000 | 0.0 | 0.0 |
| cascade alt (0.50-0.85) | 0% | 0.268 | 0.194 | 0.194 | 0.415 | 0.453 | n/a | 100% | 0.0000 | 0.0000 | 0.0 | 0.0 |
| LLM-only | 100% | 0.268 | 0.194 | 0.194 | 0.415 | 0.453 | n/a | 100% | 0.0000 | 0.0000 | 0.1 | 0.1 |

## Exit gate

Cascade recovers most of LLM-only accuracy at under 40% escalation: **NOT MET** (not met: LLM-only macro-F1 0.268 does not beat encoder-only 0.268, so there is no accuracy for the cascade to recover).

## Threshold sweep

210 (low, high) pairs on a 0.05 grid, using the cached LLM answers. Best pair under each escalation cap:

| Max escalation | low | high | Escalation | Macro-F1 | Recovered | $ per 1k |
|---|---|---|---|---|---|---|
| 5% | 0.05 | 0.10 | 0% | 0.268 | n/a | 0.0000 |
| 10% | 0.05 | 0.10 | 0% | 0.268 | n/a | 0.0000 |
| 20% | 0.05 | 0.10 | 0% | 0.268 | n/a | 0.0000 |
| 30% | 0.05 | 0.10 | 0% | 0.268 | n/a | 0.0000 |
| 40% | 0.05 | 0.10 | 0% | 0.268 | n/a | 0.0000 |
| 50% | 0.05 | 0.10 | 0% | 0.268 | n/a | 0.0000 |
| 75% | 0.05 | 0.10 | 0% | 0.268 | n/a | 0.0000 |
| 100% | 0.05 | 0.10 | 0% | 0.268 | n/a | 0.0000 |
