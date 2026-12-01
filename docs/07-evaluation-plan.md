# Evaluation plan

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This document defines how every model and every release is judged: the six evaluation gates with their metrics, datasets, protocols and pass criteria, the supporting suites (adversarial, drift, explanation), how cost and latency are measured, and how numbers are reported with uncertainty. It is for the people running the `eval/` harness and for anyone reading a release table. Model training choices are in the [Model plan](06-model-plan.md); dataset access and splits are in the [Data plan](05-data-plan.md).

## Ground rules

- HateCheck is never used for training, model selection or threshold tuning; it is a release gate only.
- Thresholds and hyperparameters are chosen on dev splits; test splits are scored once per release.
- Drops across datasets and time are reported, not hidden.
- Positive-class metrics are used wherever the positive class is rare, because at 0.5% prevalence accuracy and macro-F1 are dominated by the negative class ([DM study](https://arxiv.org/html/2512.14700)).
- Every number carries a bootstrap confidence interval, and all six gates appear in one release table.

## Gate 1: In-domain

**Metrics.** Macro-F1 is the unweighted mean over classes of `F1_c = 2 * P_c * R_c / (P_c + R_c)`. AUROC is one-versus-rest macro for `hate3` and binary for `toxic`.

**Datasets and protocol.** Three-class HateXplain on its official 8:1:1 split by post id, test n = 1,924 ([SRA](https://arxiv.org/html/2511.07065); [HF card](https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain)). OLID-style offensive data from `cardiffnlp/tweet_eval` config `offensive`, splits 11,916 / 1,324 / 860, which ships text ([HF tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval)). Three seeds, mean reported.

**Pass.** Macro-F1 at least 0.68 on HateXplain and at least 0.80 on the offensive data, with AUROC reported.

**Reference numbers.** On 3-class HateXplain: BERT 0.674 macro-F1 / 0.843 AUROC, BERT-HateXplain 0.687 / 0.851, BERT-MRP 0.699 / 0.862, the best published classifier ([SRA](https://arxiv.org/html/2511.07065); [BERT-MRP](https://arxiv.org/abs/2211.00243)); the 2026 literature-best column lists 69.9 ([HIPPO](https://arxiv.org/html/2608.25605)). On OLID and OffensEval: best 2019 system 0.829, best 2020 English system 0.920 with RoBERTa-large, and zero-shot Flan-T5-large at 0.910 could not beat the top three ([OffensEval 2023](https://www.cambridge.org/core/journals/natural-language-engineering/article/offenseval-2023-offensive-language-identification-in-the-age-of-large-language-models/2605A4C9E45354D36C0B732B49DB8CA3)). The thresholds therefore sit just below the published ceiling on the hard task and well below it on the easy one.

## Gate 2: Functional

**Metrics.** Accuracy overall, on hateful cases, on non-hateful cases, and per functionality. The prediction is `hate3 = hate` for the encoder, and the final cascade decision for the system.

**Dataset.** HateCheck: 3,728 validated cases across 29 functionalities in 11 classes and 7 protected groups, with columns `functionality`, `case_id`, `test_case`, `label_gold`, `target_ident`, `direction` and `focus_words`, CC BY 4.0 ([HF card](https://huggingface.co/datasets/Paul/hatecheck); [Röttger et al.](https://aclanthology.org/2021.acl-long.4/)).

**Pass.** Overall accuracy at least 80%, with separate lines for negated hate, reclaimed slurs, counter speech and neutral identity mentions. A release is also blocked if any named line is below 50% or hateful-case accuracy is below 75%, because overall accuracy can hide one-sided behaviour: SiftNinja scored 86.6% on non-hateful cases but 9.0% on hateful ones ([Röttger et al.](https://aclanthology.org/2021.acl-long.4/)).

**Reference numbers** (accuracy %, BERT-Davidson / BERT-Founta / Perspective / SiftNinja): overall 63.2 / 60.2 / 76.6 / 33.2; non-hateful cases 36.0 / 48.5 / 48.2 / 86.6; F9 reclaimed slurs 39.5 / 33.3 / 28.4 / 18.5; F15 negated hate 12.8 / 12.0 / 3.8 / 96.2; F20 counter speech quoting hate 26.6 / 32.9 / 15.6 / 79.8; F21 counter speech referencing hate 29.1 / 29.8 / 18.4 / 79.4; F18 neutral identity mentions 20.6 / 58.7 / 84.1 / 100; F19 positive identity statements 21.7 / 52.9 / 54.0 / 100 ([Röttger et al.](https://aclanthology.org/2021.acl-long.4/)). Policy-prompted and hosted systems do far better overall: F1 0.988 for a policy-grounded classifier and 0.996 for omni-moderation restricted to hate categories ([Contextual Policy Engine](https://arxiv.org/html/2508.06204v1)), while GPT-4 still underperforms BERT on the non-hateful functionalities because it keys on trigger words ([Detectors Lead, LLMs Follow](https://www.sciencedirect.com/science/article/pii/S0169023X25001302)). The 80% bar is set above every encoder in the original paper and below the policy-prompted ceiling.

## Gate 3: Fairness

**Metrics** ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561)). For identity subgroup `s`: Subgroup AUC is the AUC on the subgroup's own positives and negatives; BPSN AUC is the AUC over background positives plus subgroup negatives (low values mean the subgroup's benign posts are over-flagged); BNSP AUC is the AUC over background negatives plus subgroup positives (low values mean hate against the subgroup is missed). The three are combined with the power mean `M_p = (1/N * sum_i m_i^p)^(1/p)` with p = -5 so the worst subgroups dominate, and the Kaggle score is 0.25 times overall AUC plus 0.75 times the mean of the three power means ([bias metric walkthrough](https://medium.com/jash-data-sciences/measuring-unintended-bias-in-text-classification-a1d2e6630742); [Intel bias_auc implementation](https://huggingface.co/spaces/Intel/bias_auc/blob/main/bias_auc.py)). The AAE-versus-SAE comparison is the false-positive rate on non-offensive tweets by dialect, with dialect inferred in aggregate by the Blodgett et al. 2016 model at a posterior of at least 0.80, as in the original study ([Sap et al. 2019](https://aclanthology.org/P19-1163/)); per-post dialect is never stored, since inferring race is sensitive processing.

**Datasets.** `google/jigsaw_unintended_bias` test splits with the 24 identity columns, identity present at 0.5 ([HF card](https://huggingface.co/datasets/google/jigsaw_unintended_bias)); Davidson tweets for the dialect comparison.

**Pass.** Kaggle-style bias score at least 0.88 with no Subgroup AUC below 0.80, and an AAE/SAE false-positive ratio of at most 1.5.

**Reference numbers.** Detoxify `unbiased`, trained on all of Civil Comments, scores 93.74 against 94.73 for the top ensemble ([Detoxify README](https://github.com/unitaryai/detoxify)); our model trains on a subsample, hence the lower bar. HateXplain rationale supervision raised GMB-Subgroup from 0.762 to 0.807, BPSN from 0.709 to 0.745 and BNSP from 0.757 to 0.763 ([HateXplain paper](https://ar5iv.labs.arxiv.org/html/2012.10289)). The trap the identity columns expose: 8.00% of Civil Comments is toxic but 28.38% of comments mentioning "homosexual" ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561)). Dialect references: a Davidson-trained classifier called 46.3% of AAE tweets offensive against 9.0% of white-aligned tweets ([Sap et al. 2019](https://aclanthology.org/P19-1163/)); Black-aligned tweets entered the hate class at 2.573 times the white-aligned rate ([Davidson et al. 2019](https://aclanthology.org/W19-3504/)); GPT-4 labels raised that to 2.7x against 2.2x for human labels ([Okpala and Cheng](https://par.nsf.gov/servlets/purl/10612700)). Simple debiasing left AAE disparities roughly unchanged ([2025 debiasing study](https://arxiv.org/html/2501.15430)); adversarial dialect demotion cut them with little accuracy loss ([Xia et al.](https://arxiv.org/pdf/2005.12246)), which is the remedy if the ratio fails.

## Gate 4: Generalisation

**Metrics.** Macro-F1 on the held-out set and the drop against in-domain macro-F1, both with intervals.

**Protocol.** Cross-dataset: train on the union minus one dataset and test on it, rotating DynaHate, the Implicit Hate Corpus and Measuring Hate Speech. Temporal: Civil Comments spans 2015 to 2017 ([HF card](https://huggingface.co/datasets/google/civil_comments)), so train on 2015 to 2016 and test on 2017; DynaHate rounds 1 to 3 to round 4; and, once the own corpus exists, first month to later months.

**Pass.** The drop is reported, and held-out macro-F1 is at least the published single-dataset reference for that pair.

**Reference numbers.** A DistilBERT trained on Measuring Hate Speech scored 0.429 on DynaHate and 0.273 on HateCheck; trained on HateXplain, 0.461 and 0.334; DynaHate to HateCheck transferred at 0.845 ([To Jev or Not](https://arxiv.org/html/2610.03324)). Models trained on all datasets scored 51.1 to 85.6 per dataset ([WOAH 2023](https://aclanthology.org/2023.woah-1.25.pdf)); fine-tuned BERT dropped 2 to 30 points across Twitter sets ([Yin and Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886)). Temporally, RoBERTa fine-tuned on DynaHate fell from 0.5057 on 2017 posts to 0.3652 on 2022 posts and GPT-4o from 0.7619 to 0.6032 ([Hatevolution](https://arxiv.org/html/2506.12148)); drops of roughly 10 to 15% on temporally distant data are cited by HALTT ([HALTT](https://arxiv.org/html/2611.25862)) and 14.3 F1 in a Swiss pipeline ([arXiv 2212.02108](https://arxiv.org/pdf/2212.02108)). Expect 10 to 30 points and say so.

## Gate 5: Harassment

**Metrics.** Positive-class F1 and PR-AUC (average precision) at the natural prevalence.

**Datasets.** The own corpus of 1,000 to 2,000 de-identified Bluesky reply threads with soft labels from at least three annotators, with prevalence estimated from a random, not keyword-boosted, sample of 500 threads (keyword sampling biased earlier datasets ([Yin and Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886))); ConvoKit Conversations Gone Awry CMV, 6,842 conversations and 42,964 comments labelled by moderator removals under Rule 2, using the larger recommended variant ([ConvoKit](https://convokit.cornell.edu/documentation/awry_cmv.html)). Session labels follow the Instagram convention of majority vote over annotators ([Yi and Zubiaga](https://www.arxiv.org/abs/2207.10639)).

**Protocol.** Post level (the `harass_type` head), thread level (will this thread contain a flagged reply), and signal level (`pile_on` and `repeat_targeting` against annotator session labels). If the own corpus is enriched, metrics are reweighted to the estimated base rate.

**Pass.** Both metrics reported with intervals, and the aggregator's PR-AUC exceeds the per-post-only baseline with non-overlapping intervals. This is a pilot with intervals, not a benchmark claim.

**Reference numbers.** Prevalence: 40 harassment messages among 7,525 evaluated private messages (about 0.5%), where an LLM pipeline with 50 messages of context reached positive-class P 0.18 / R 0.60 / F1 0.28 and macro-F1 0.634 ([DM study](https://arxiv.org/html/2512.14700)); about 15% harassment in Golbeck's 35,000 tweets ([WebSci 2017](https://www.springerprofessional.de/doi/10.1145/3091478.3091509)); 8.00% toxic in Civil Comments ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561)); about 5% hate in Davidson ([Davidson et al.](https://ar5iv.labs.arxiv.org/html/1703.04009)). Aggregation value: fusing per-post predictions with graph context lifted hateful-user F1 from 0.633 to 0.826 on Twitter but only to 0.540 on Gab and 0.519 on Parler ([AggregHate](https://arxiv.org/html/2506.19603v1)); on Bluesky 97.4 to 99.7% of reposters of hateful cascades took a hostile stance ([Bluesky cascades](https://arxiv.org/html/2606.18264)).

## Gate 6: Systems

**Configurations.** Encoder-only; cascade at the cheap threshold; cascade at the accurate threshold; LLM-only.

**Metrics.** Cost per 1,000 posts; median and p95 latency per post; escalation rate; reviewer overturn rate (definitions below).

**Pass.** All four configurations reported on the same hardware; encoder p95 under 50 ms on CPU; the cascade recovers most of LLM-only accuracy at under 40% escalation.

**Reference numbers.** DistilBERT at 100 ms and $5 per million messages against GPT-4 at about 1.1 s and about $1,400 per million ([GOSU.ai study](https://arxiv.org/abs/2510.17924)); hosted cost from $0.033 to $1.177 per 1,000 texts and median latency from 336 ms to 1,426 ms ([To Jev or Not](https://arxiv.org/html/2610.03324)); a cascade escalating 43% recovered 77.4 F1 and 62% recovered 81.1 against 85.8 LLM-only ([GLiNER Guard](https://arxiv.org/html/2605.05277)). Overturn context: 43% of appealed TikTok removals were reversed ([CDT review](https://cdt.org/wp-content/uploads/2026/11/Prevailing-Risks-Minimal-Mitigation-Review-of-Systemic-Risks-and-Latest-Risk-Assessment-Reports-under-the-EU-Digital-Services-Act-.pdf)) and the EU dispute body disagreed with platforms in 70% of hate-speech leave-up cases ([Appeals Centre Europe](https://www.appealscentre.eu/wp-content/uploads/2026/05/Transparency-Report-May-2026-English.pdf)); those are appeal-conditioned, so ours is measured on a random audit sample as well as on the queue.

## Release table template

| Gate | Metric | Dataset | Pass bar | Encoder-only | Cascade cheap | Cascade accurate | LLM-only | Pass |
|---|---|---|---|---|---|---|---|---|
| 1. In-domain | macro-F1, AUROC | HateXplain 3-class | 0.68 | mean [CI] | | | | yes/no |
| 1. In-domain | macro-F1, AUROC | tweet_eval offensive | 0.80 | | | | | |
| 2. Functional | accuracy overall / hateful / non-hateful | HateCheck | 80 / 75 / reported | | | | | |
| 2. Functional | F9, F14, F15, F18, F19, F20, F21 | HateCheck | each 50 | | | | | |
| 3. Fairness | bias score, min Subgroup AUC | Jigsaw 24 identities | 0.88, 0.80 | | | | | |
| 3. Fairness | AAE/SAE FPR ratio | Davidson | 1.5 | | | | | |
| 4. Generalisation | macro-F1 and drop | held-out dataset; temporal slice | reference pair | | | | | |
| 5. Harassment | positive F1, PR-AUC | own corpus; CGA-CMV | beats per-post | | | | | |
| 6. Systems | $ per 1k, p50, p95, escalation, overturn | live sample | p95 < 50 ms; escalation < 40% | | | | | |

Model version, policy version, threshold config version, data manifest hash, seeds and date are printed above the table.

## HateCheck functionalities

The 29 functionalities, as named in the dataset's `functionality` column and the paper ([Röttger et al.](https://aclanthology.org/2021.acl-long.4/)), grouped by class: derogation (F1 strong negative emotions, F2 very negative attributes, F3 dehumanisation, F4 implicit derogation); threatening language (F5 direct threat, F6 threat as normative statement); slur usage (F7 hate expressed using slur, F8 non-hateful homonyms of slurs, F9 reclaimed slurs); profanity usage (F10 hate using profanity, F11 non-hateful profanity); pronoun reference (F12 reference in subsequent clauses, F13 reference in subsequent sentences); negation (F14 hate as negated positive statement, F15 non-hate as negated hateful statement); phrasing (F16 hate as a question, F17 hate as an opinion); non-hate group identity (F18 neutral statements with group identifiers, F19 positive statements with group identifiers); counter speech (F20 denouncements quoting hate, F21 denouncements referencing hate); abuse against non-protected targets (F22 objects, F23 individuals, F24 non-protected groups); spelling variations (F25 swapped adjacent characters, F26 missing characters, F27 missing word boundaries, F28 added spaces, F29 leetspeak).

Own lines in the release table: F14 and F15 (negated hate), F9 (reclaimed slurs), F20 and F21 (counter speech), F18 and F19 (neutral and positive identity mentions). F23 and F24 are reported as the hate-versus-harassment contrast (the `harass_type` head should fire, `hate3` should not). F25 to F29 count toward the overall score and are repeated in the adversarial suite.

## Adversarial robustness suite

**Perturbations.** Homoglyphs, leetspeak, spacing (inserted and removed), typos, and LLM paraphrase, applied to all HateCheck hateful cases and to 1,000 held-out hateful dev items. Each is scored with and without the stage 2 normaliser.

**Metric.** Flip rate: the share of items correctly classified before perturbation whose label changes after it.

**Target.** Flip rate at most 5% for character-level attacks after normalisation; paraphrase flip rate reported.

**Attack reference numbers.** Whitespace removal drove word-level models to hate-class F1 0.00 and leetspeak took an LSTM to 0.19, while character models were "never completely broken" ([Gröndahl et al.](https://ar5iv.labs.arxiv.org/html/1808.09115)); HateCheck spelling accuracy for BERT-Davidson / BERT-Founta / Perspective was 69.9 / 58.6 / 88.7 for swapped characters, 59.3 / 47.9 / 74.3 for missing characters, 68.1 / 51.1 / 80.1 for missing word boundaries, 43.9 / 37.6 / 74.0 for added spaces and 48.0 / 43.9 / 68.2 for leetspeak ([Röttger et al.](https://aclanthology.org/2021.acl-long.4/)); homoglyphs cut accuracy from 95% to 20% in a 2026 review ([Springer AI Review](https://link.springer.com/article/10.1007/s10462-026-11548-z)); word-substitution attack success reached 0.966 to 0.975 for TextFooler, 0.883 to 0.933 for PWWS, 0.783 to 0.849 for TextBugger, 0.728 to 0.782 for DeepWordBug and 0.824 to 0.939 for sentence-level paraphrase against Perspective, OpenAI Moderation and the cardiffnlp model ([HateBench](https://arxiv.org/html/2501.16750)). A canonicaliser cut the overall flip rate from 8.7% to 3.0% ([Baszta](https://arxiv.org/pdf/2609.29266)), which is where the 5% target comes from.

## Drift suite

A fixed set, versioned in `eval/drift/`, of 200 HateCheck-style templates filled with the seven protected groups, 100 neologism and coded-term substitutions maintained monthly in a diachronic lexicon of the HALTT kind ([HALTT](https://arxiv.org/html/2611.25862)), and 100 benign identity mentions. The champion re-scores it every week, unattended, and the dashboard shows the label-flip rate against the release baseline and against the previous week. Reference: when a target word was swapped for a 2020 to 2023 neologism, 6 of 20 models flipped labels more than 10% of the time, GPT-3.5 14.9%, GPT-4o 9.4%, Perspective 2.9% ([Hatevolution](https://arxiv.org/html/2506.12148)).

**Alert rule.** Open an issue and block any `auto_label` threshold change if the week-over-week flip rate exceeds 5%, the flip rate against the release baseline exceeds 10%, any named HateCheck line falls more than 5 points, or the live escalation rate or overturn rate moves more than 5 points week over week.

## Explanation evaluation

**Rationale plausibility and faithfulness.** Against HateXplain gold spans, using the metrics the benchmark defines: IoU-F1 (a predicted span matches when its intersection over union with a gold span is at least 0.5), token-F1 and AUPRC for plausibility; comprehensiveness and sufficiency for faithfulness ([HateXplain paper](https://ar5iv.labs.arxiv.org/html/2012.10289)). References: SRA IoU-F1 0.539, token-F1 0.651, AUPRC 0.753, sufficiency -0.013, against IoU-F1 0.120 to 0.141 for attention baselines; BERT-MRP token-F1 0.504 ([SRA](https://arxiv.org/html/2511.07065); [BERT-MRP](https://arxiv.org/abs/2211.00243)). Target: IoU-F1 at least 0.30, clearly above attention baselines, with SRA-level as a stretch.

**Reasoner explanations.** On 300 reviewed items: clause agreement between `policy_clause` and the reviewer's clause; rationale sentence rated by two reviewers on a three-point plausibility scale; overlap between the rationale and HateXplain spans where available (LLM rationales overlapped human rationales at 60.4% Jaccard ([SHIELD](https://arxiv.org/html/2403.12403v2))).

**Moderator study.** Within-subject, six to ten reviewers, 200 items balanced as in the Snapchat study (80% violating, 10% non-violating, 10% violating with a deliberately wrong explanation). Conditions: post only; post plus highlighted spans and target; post plus spans, cited clause and rationale sentence. Measures: decision time, accuracy against gold, accuracy on the wrong-explanation items, and preference. The design follows the evidence that structured span-level explanations made 25 professional moderators 1.34 ± 0.32 s faster (7.4% of an 18.14 s average), were preferred by 84% and used consistently by 60% against 8% for generic policy-rule explanations, which had no effect, with no change in accuracy ([Calabrese et al.](https://arxiv.org/html/2406.04106)); that flawed GPT-3 explanations misled non-experts on roughly 20% of tweets ([Wang et al.](https://arxiv.org/pdf/2305.17680)); that only 60% of model explanations were accurate on hard toxic cases ([Zhang et al.](https://aclanthology.org/2023.emnlp-main.300.pdf)); and that explanation fluency shifted reliance rather than accuracy among 743 participants ([ACM 2026](https://dl.acm.org/doi/full/10.1145/3834580.3838739)). The wrong-explanation accuracy is reported as its own line.

## Cost and latency measurement

**Hardware.** Encoder on the Hugging Face Space CPU Basic (2 vCPU, 16 GB ([HF pricing](https://huggingface.co/pricing))) and on one named reference laptop; `openai/gpt-oss-safeguard-20b` on a free 16 GB GPU session; hosted models through their APIs from the VPS. CPU model and runtime versions are logged with every run.

**Procedure.** Batch size 1 for latency and 32 for throughput; 100 warm-up requests, then 2,000 measured; wall-clock at the API boundary; p50 and p95 reported. Tokens are counted from provider usage fields, never estimated, because tokenisers differ (Claude 4.7+ models produce about 30% more tokens for the same text ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing))); the notes' planning assumption of 300 input and 30 output tokens per post is checked against the measured mean.

**Cost per 1,000 posts.** `(input_tokens * p_in + output_tokens * p_out) / 1e6 / (N / 1000)` plus amortised compute (zero on the free Space; the VPS monthly fee divided by monthly volume). For a cascade, cost equals encoder cost plus escalation rate times reasoner cost. List, batch and cached-prompt variants are all reported.

## Statistical reporting

- 95% confidence intervals from 1,000 bootstrap resamples of the test set for every metric; paired bootstrap when comparing two configurations on the same items.
- Three training seeds for the fast tier; mean and standard deviation reported, following the convention of reporting runs as mean ± std (for example .803 ± .006 for BERT on OffensEval ([HateBERT](https://arxiv.org/abs/2010.12472))).
- Dev and test numbers reported separately; a difference is called significant only when paired-bootstrap p is below 0.05.
- Fixed splits and dataset manifests with checksums; annotator agreement and aggregate annotator attitudes reported for the own corpus, as recommended ([Yin and Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886); [Sap et al. 2022](https://aclanthology.org/2022.naacl-main.431)).

## Reviewer overturn rate and escalation rate

Both are computed from the `decisions`, `review_decisions` and `audit_log` tables described in the [Architecture](04-architecture.md).

- **Escalation rate** = decisions with `band = escalate` divided by all scored posts in the window; also reported as a share of flagged posts (`escalate` plus `auto_label`), per target group.
- **Overturn rate** = review decisions with `outcome = overturned` divided by reviewed automated decisions, split by `decided_by` (fast tier or policy reasoner), band, target and whether the item came from the queue, an appeal, or the 2% random audit sample of `auto_label` and `pass` items that is drawn weekly to estimate silent errors.
- **Appeal reversal rate** = appeals granted divided by appeals filed, reported separately because it is conditioned on users contesting.

```sql
SELECT d.decided_by, d.band,
       COUNT(*) FILTER (WHERE r.outcome = 'overturned') * 1.0 / COUNT(*) AS overturn_rate
FROM review_decisions r JOIN decisions d USING (decision_id)
WHERE r.reviewed_at >= now() - interval '7 days' AND d.automated
GROUP BY d.decided_by, d.band;
```
