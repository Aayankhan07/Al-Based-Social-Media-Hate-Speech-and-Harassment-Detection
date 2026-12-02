# Harassment layer: Gate 5 on CGA-CMV (hf:twitter-roberta-base-hate-latest)

- **Date:** 2026-12-02
- **Scorer:** hf:twitter-roberta-base-hate-latest (per-utterance fast-tier scores)
- **Conversations:** train 900, val 300, test 300 (cap 1500, seed 0)
- **Flag threshold:** risk >= 0.5
- **Prevalence:** CGA-CMV is 0.5 by construction; realistic rows reweight negatives to 0.05 (assumed thread-level rate; sensitivity at 0.01).
- **Task:** forecast derailment from the conversation prefix (final comment removed), fit on train, thresholds on val, test scored once.

## Results (test split; 95% stratified bootstrap intervals)

| dataset | prevalence | system | positive_f1 | f1_lo | f1_hi | pr_auc | pr_lo | pr_hi | threshold | n | n_pos |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cga_cmv | as sampled | per_post | 0.652 | 0.625 | 0.680 | 0.554 | 0.503 | 0.624 | 0.004 | 300 | 150 |
| cga_cmv | as sampled | rules | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 | n/a | 300 | 150 |
| cga_cmv | as sampled | gbm | 0.667 | 0.659 | 0.673 | 0.649 | 0.588 | 0.715 | 0.087 | 300 | 150 |
| cga_cmv | as sampled | gbm_flagged_view | 0.667 | 0.667 | 0.667 | 0.502 | 0.491 | 0.528 | 0.481 | 300 | 150 |
| cga_cmv | 0.05 | per_post | 0.096 | 0.057 | 0.152 | 0.067 | 0.053 | 0.107 | 0.130 | 300 | 150 |
| cga_cmv | 0.05 | rules | 0.000 | 0.000 | 0.000 | 0.050 | 0.050 | 0.050 | n/a | 300 | 150 |
| cga_cmv | 0.05 | gbm | 0.187 | 0.127 | 0.274 | 0.132 | 0.095 | 0.238 | 0.754 | 300 | 150 |
| cga_cmv | 0.05 | gbm_flagged_view | 0.068 | 0.031 | 0.123 | 0.051 | 0.049 | 0.069 | 0.503 | 300 | 150 |
| cga_cmv | 0.01 | per_post | 0.028 | 0.016 | 0.052 | 0.019 | 0.011 | 0.048 | 0.138 | 300 | 150 |
| cga_cmv | 0.01 | rules | 0.000 | 0.000 | 0.000 | 0.010 | 0.010 | 0.010 | n/a | 300 | 150 |
| cga_cmv | 0.01 | gbm | 0.026 | 0.000 | 0.065 | 0.055 | 0.031 | 0.161 | 0.974 | 300 | 150 |
| cga_cmv | 0.01 | gbm_flagged_view | 0.021 | 0.009 | 0.045 | 0.010 | 0.010 | 0.024 | 0.503 | 300 | 150 |

## Pass rule

Aggregator PR-AUC interval entirely above the per-post-only interval:

- gbm vs per_post at 0.05: no
- rules vs per_post at 0.05: no

## Permutation importance (GBM, test, average precision)

| feature | importance |
|---|---|
| risk_last | 0.0704 |
| mean_gap_log | 0.0657 |
| duration_log | 0.0156 |
| last_gap_log | 0.0141 |
| len_last_log | 0.0118 |
| max_authors_per_target | 0.0035 |
| risk_mean | 0.0022 |
| n_posts | 0.0019 |
| risk_max | 0.0018 |
| n_authors | 0.0014 |

_`rules` replays pile_on / repeat_targeting through HarassmentAggregator over flagged posts; `per_post` is the maximum risk in the prefix; `gbm_flagged_view` sees only flagged posts without scores, as the runtime aggregator does._
