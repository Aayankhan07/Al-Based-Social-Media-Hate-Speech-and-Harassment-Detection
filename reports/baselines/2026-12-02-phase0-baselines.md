# Phase 0 baseline table

Date 2026-12-02 · rows per dataset 2000 · seed 0 · manifest `c312b37e5f23` · policy policy-1.0.0

| Scorer | HateXplain hate-vs-normal F1 | Davidson hate-vs-neither F1 | HateXplain hate-vs-rest F1 | Davidson hate-vs-rest F1 | HateXplain 3-class F1 (bar 0.68) | OLID F1 (bar 0.80) | HateCheck acc (bar 0.80) | HC negated hate | HC reclaimed slurs | HC counter speech | HC neutral identity | Bias score (bar 0.88) | Min subgroup AUC | Davidson F1 drop | Subgroups (n>=100) | Median ms/post (CPU) | p95 ms/post (CPU) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hf:twitter-roberta-base-hate-latest | 0.771 | 0.938 | 0.662 | 0.386 | 0.426 | 0.559 | 0.696 | 0.573 | 0.700 | 0.781 | 0.994 | 0.762 | 0.686 | 0.032 | 9.000 | 67.393 | 83.362 |
| detoxify:unbiased | 0.647 | 0.724 | 0.642 | 0.617 | 0.502 | 0.779 | 0.526 | 0.580 | 0.520 | 0.631 | 0.914 | 0.909 | 0.795 | -0.092 | 9.000 | 111.361 | 214.018 |
| omni | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Comparison with published numbers

| Scorer | Metric | Ours | Published | Diff | Within 0.05 |
|---|---|---|---|---|---|
| hf:twitter-roberta-base-hate-latest | hatexplain_card_macro_f1 | 0.771 | 0.845 | -0.074 | False |
| hf:twitter-roberta-base-hate-latest | davidson_card_macro_f1 | 0.938 | 0.925 | 0.013 | True |

## Notes

- hate-vs-normal / hate-vs-neither: offensive rows removed, the setting of the cardiffnlp model card and the one compared with published numbers. hate-vs-rest: offensive counted as not-hate, the harder setting a deployed system faces.
- The published numbers use the authors' own splits of training data; ours use the HateXplain test split and a seeded sample of Davidson (which ships one split). Differences of a few points are expected.
- cardiffnlp matches the card on Davidson but is about 7 points under it on HateXplain; the card scores the authors' own split, which overlaps the model's training data (ADR-025).
- Bias score is the Jigsaw generalised mean (p = -5) over Subgroup, BPSN and BNSP AUCs on up to 10,000 identity-annotated rows of the Kaggle private test set (`data/raw/jigsaw_bias`); only subgroups with at least 100 rows are scored, since smaller ones give noise AUCs.
- Latency is single-post PyTorch fp32 on the development laptop (2 cores, other processes stopped); the Phase 1 50 ms target applies to the ONNX INT8 export.
- AAE vs SAE false-positive comparison needs the Blodgett dialect model run offline; it is a Phase 1 exit item and is not in this table.
- Detoxify and omni-moderation are mapped onto the hate / offensive / normal heads as described in `eval/baseline_scorers.py`; omni-moderation needs an OpenAI key and is skipped without one.

- omni: skipped (omni-moderation needs OPENAI_API_KEY (or HHD_OPENAI_API_KEY); the endpoint is free but keyed)
