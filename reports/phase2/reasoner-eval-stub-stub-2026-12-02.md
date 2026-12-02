# Reasoner evaluation: stub stub

Date 2026-12-02; policy policy-1.0.0; seed 0; sample 300 posts over hatexplain, hatecheck, olid. New calls this run 300, cache hits 0. Prices from `config/pricing.yaml` row `stub/stub` (USD per 1M tokens).

The reasoner sees the post text only (no fast-tier scores), so these are LLM-only numbers. HateXplain is scored 3-class (hate, offensive, normal); HateCheck as hateful versus not; OLID as offensive versus not.

| Dataset | n | Macro-F1 | Accuracy | Invalid JSON | Fallback | In tok/post | Out tok/post | $ per 1k | $ per 1k (cached) | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hatexplain | 100/100 | 0.194 | 0.410 | 0.000 | 0.000 | 6598 | 46 | 0.0000 | 0.0000 | 0 | 0 |
| hatecheck | 100/100 | 0.194 | 0.240 | 0.000 | 0.000 | 6560 | 46 | 0.0000 | 0.0000 | 0 | 0 |
| olid | 100/100 | 0.415 | 0.710 | 0.000 | 0.000 | 6608 | 46 | 0.0000 | 0.0000 | 0 | 0 |
| **all** | 300 | 0.268 (mean) | 0.453 (mean) | 0.000 | 0.000 | | | 0.0000 | 0.0000 | 0 | 0 |

HateCheck hateful-case accuracy 0.000, non-hateful 1.000.

## Explanation plausibility (HateXplain rationales)

Quoted `spans` mapped to HateXplain tokens and compared with the annotators' majority rationale (token mask averaged over annotators, binarised at 0.5), as in the HateXplain paper. Target from docs/07: IoU-F1 at least 0.30.

| Posts with gold rationale | IoU-F1 | Token P | Token R | Token F1 | Posts with spans | Spans found in text |
|---|---|---|---|---|---|---|
| 59 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | n/a |

Cache: `reports/reasoner_cache/stub__stub__policy-1.0.0.jsonl`.
