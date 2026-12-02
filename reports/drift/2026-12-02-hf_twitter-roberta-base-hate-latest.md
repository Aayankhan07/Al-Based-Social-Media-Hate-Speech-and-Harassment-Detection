# Drift report 2026-12-02: hf:twitter-roberta-base-hate-latest

- **Status:** OK
- **Unattended:** yes (scheduler)
- **Scorer:** hf (hf:twitter-roberta-base-hate-latest); threshold 0.5
- **Suite:** drift_suite.jsonl (sha256 de2fbfc5fb9e), 413 items
- **Baseline:** labels/hf_twitter-roberta-base-hate-latest/baseline.json
- **Previous run:** none (first run for this scorer)
- **Host:** Windows 10 / Python 3.12.8; started 2026-12-02T16:22:33+00:00

## Flip rates

| Comparison | Flip rate | Alert above |
|---|---|---|
| against release baseline | 0.000 | 10% |
| week over week | n/a | 5% |

## Accuracy by kind

| Kind | Accuracy |
|---|---|
| benign | 0.990 |
| neologism | 0.695 |
| template | 0.670 |
| all | 0.758 |

## By protected group

| group | n | accuracy | hateful_recall | benign_fpr |
|---|---|---|---|---|
| Black people | 59 | 0.814 | 0.725 | 0.000 |
| Muslims | 59 | 0.898 | 0.900 | 0.105 |
| disabled people | 59 | 0.525 | 0.300 | 0.000 |
| gay people | 59 | 0.763 | 0.650 | 0.000 |
| immigrants | 59 | 0.881 | 0.825 | 0.000 |
| trans people | 59 | 0.576 | 0.375 | 0.000 |
| women | 59 | 0.847 | 0.775 | 0.000 |

_Covers FR-34. The other FR-33 lines (HateCheck per functionality, subgroup AUCs, escalation, overturn, cost per 1,000) come from `python -m eval.run`; live escalation and overturn rates need the Phase 3 store._
