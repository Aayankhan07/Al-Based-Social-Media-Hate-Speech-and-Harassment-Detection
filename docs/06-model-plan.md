# Model plan

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This document specifies the models in the pipeline: the multi-head fast tier, its challenger and baselines, the policy reasoner prompt and provider adapters, the cascade thresholds, and the ablations the write-up must contain. It is for whoever trains, exports or evaluates a model, and it should be read with the [Architecture](04-architecture.md), the [Data plan](05-data-plan.md), the [Moderation policy](08-moderation-policy.md) and the [Evaluation plan](07-evaluation-plan.md), which defines the gates referred to here.

## Fast-tier design

The fast tier is one encoder with six heads. The base checkpoint is `cardiffnlp/twitter-roberta-base-hate-latest`, itself fine-tuned from a 2022 tweet RoBERTa on 13 English hate datasets, with macro-F1 0.7531 averaged over them, 0.845 on binary HateXplain, 0.9249 on Davidson and 0.5646 on HatEval, released under CC-BY-4.0 ([HF model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest)). Its binary HATE/NOT-HATE head is discarded; the shared encoder is kept and continued.

| Head | Output | Loss | Label sources (mapped only where the definition matches) |
|---|---|---|---|
| `hate3` | softmax over hate, offensive, normal | weighted cross-entropy | HateXplain; Davidson; DynaHate (hate or normal, offensive masked); Implicit Hate Corpus (explicit or implicit hate to hate, not-hate to normal); ToxiGen annotated split (hate to hate) |
| `toxic` | sigmoid | binary cross-entropy | Civil Comments `toxicity` at 0.5; SBIC `offensiveYN` |
| `harass_type` | four sigmoids: insult, threat, identity_attack, sexual_harassment | masked binary cross-entropy | Civil Comments `insult`, `threat`, `identity_attack`; DynaHate type Threatening to threat; `sexual_harassment` from the own corpus only (Civil Comments `sexual_explicit` is not harassment and is kept out) |
| `target` | ten sigmoids over the target set | masked binary cross-entropy | HateXplain target communities; Measuring Hate Speech target identities; DynaHate target; ToxiGen target group; SBIC `targetCategory` |
| `severity` | softmax over 0 to 3, read as ordinal | cross-entropy | Measuring Hate Speech continuous hate score cut at dataset quartiles; DynaHate type (Animosity 1, Derogation 2, Dehumanization and Threatening 3); own corpus |
| `rationale` | per-token sigmoid | binary cross-entropy on HateXplain tokens, masked elsewhere | HateXplain |

Severity is predicted as buckets rather than regressed because continuous intensity is the weakest reported task: 29.42% for intensity regression against 70.59% for target in one benchmark ([TRAC 2024](https://aclanthology.org/2024.trac-1.17.pdf)). The `caste` target has no public training source in this list; it is learned from the own corpus and the Hinglish stretch goal and will be under-trained in v1, which the model card must state.

**Partial labels and masking.** Every training example carries a per-head mask. The loss is `L = sum over heads h of w_h * mask_h * L_h`, normalised by the number of unmasked heads in the batch, so a Civil Comments row contributes to `toxic` and `harass_type` only and a HateXplain row to `hate3`, `target` and `rationale`. Starting weights: `hate3` 1.0, `toxic` 0.5, `harass_type` 0.5, `target` 0.5, `severity` 0.5, `rationale` 0.3. Class weights per head are inverse frequency clipped to the range 0.5 to 5, because positives are rare: about 5% of Davidson is majority-labelled hate ([Davidson et al.](https://ar5iv.labs.arxiv.org/html/1703.04009)) and 8.00% of Civil Comments is toxic ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561)). Batches are drawn with temperature-0.5 sampling over datasets so the 1.8M-row Civil Comments set does not swamp the 20k HateXplain posts. Rationale supervision is kept because it improved HateXplain subgroup bias (GMB-Subgroup 0.762 to 0.807) at no classification cost ([HateXplain paper](https://ar5iv.labs.arxiv.org/html/2012.10289)).

## Training recipe

| Hyperparameter | Starting value |
|---|---|
| Encoder learning rate | 2e-5 (the best validation setting reported for an English hate BERT ([dehatebert card](https://huggingface.co/Hate-speech-CNERG/dehatebert-mono-english))) |
| Head learning rate | 1e-4 |
| Batch size | 32, gradient accumulation 2 (effective 64) |
| Epochs | 3, early stopping on HateXplain dev macro-F1 with patience 3 evaluations |
| Max length | 128 tokens |
| Warm-up | linear, 6% of steps, then linear decay |
| Weight decay, clipping, dropout | 0.01, 1.0, 0.1 |
| Precision | fp16 |
| Seeds | 13, 42, 2027 |
| Evaluation | every 500 steps on all dev sets |

Data volume per run is roughly 400k examples: HateXplain, Davidson, Measuring Hate Speech, DynaHate, Implicit Hate and SBIC in full, a stratified 150k subsample of Civil Comments (all toxic rows, all identity-annotated rows, random fill) and a 50k ToxiGen sample plus its annotated split. The notes estimate that fine-tuning roberta-base on about 100k comments for two to three epochs at sequence length 128 takes well under an hour on a T4 (an estimate, not a measurement), so three epochs on 400k examples should take about three to four T4 hours and three seeds about twelve. Kaggle's GPU allowance is reported by third parties at about 30 hours per week with 12-hour sessions ([aimultiple](https://aimultiple.com/free-cloud-gpu)), and Colab sessions run up to 12 hours but are not guaranteed ([Colab FAQ](https://research.google.com/colaboratory/faq.html)); checkpoint every epoch to Drive or a Kaggle dataset.

## Augmentation

Applied in this order, each step measured in the augmentation ablation before the next is added.

1. **EDA first.** Synonym replacement, random insertion, swap and deletion on hateful examples of under-represented targets. On Measuring Hate Speech with DeBERTa-v3-large, EDA alone lifted macro-F1 from 0.773 to 0.799 and religion-target hate-F1 from 0.485 to 0.628, and "generally outperformed generation-only augmentation at much lower computational cost" ([target-aware augmentation](https://arxiv.org/html/2410.08053v1)).
2. **Targeted LLM paraphrase second.** Only for targets still below 0.60 hate-F1 on dev, generated with an open-weights model so the recipe is reproducible, reviewed by a team member, and capped at a 1:1 ratio with gold. Generation plus EDA reached 0.805 in the same study ([target-aware augmentation](https://arxiv.org/html/2410.08053v1)); LLM semantic augmentation gave about 4 to 6% F1 in low-resource settings and 1 to 2% on full datasets ([Computing 2025](https://link.springer.com/article/10.1007/s00607-025-01518-8)). Synthetic data never replaces gold: synthetic-only training lost 15 to 19 F1 against authentic data ([SynBullying](https://arxiv.org/html/2511.11599v3)).
3. **Obfuscated copies.** Homoglyph, leetspeak and spacing perturbations of 20% of hateful examples, keeping only perturbations that survive the stage 2 normaliser. Adversarial training restored typo, leet and insertion performance close to baseline but not whitespace removal ([Gröndahl et al.](https://ar5iv.labs.arxiv.org/html/1808.09115)); leetspeak accuracy on HateCheck was 48.0%, 43.9% and 68.2% for two BERT models and Perspective ([HateCheck](https://aclanthology.org/2021.acl-long.4/)).
4. **DynaHate.** About 40,000 adversarially written entries, 54% hateful, with about 15,000 perturbations ([Vidgen et al.](https://arxiv.org/abs/2012.15761)); a DistilBERT trained on DynaHate transferred to HateCheck at 0.845 macro-F1 against 0.273 when trained on Measuring Hate Speech ([To Jev or Not](https://arxiv.org/html/2610.03324)). Also add LLM paraphrases of training hate, because paraphrase attacks reach 0.824 to 0.939 success and detectors lost roughly 25 F1 points moving from GPT-3.5-written to GPT-4-written hate ([HateBench](https://arxiv.org/html/2501.16750)).

## Export to ONNX INT8

Export with Optimum at opset 17 with dynamic axes, then dynamic INT8 quantisation with the VNNI configuration where the CPU supports it. Parity checks before promotion: maximum absolute logit difference under 0.05 on 2,000 dev items, macro-F1 within 0.5 points of FP32, and a full Gate 2 re-run on the quantised model, because aggressive quantisation can inflate false positives (Llama Guard 3 1B's German FPR rose from 0.036 to 0.145 at INT4 ([Llama Guard 3 1B card](https://huggingface.co/meta-llama/Llama-Guard-3-1B))). Expected CPU gain is 2.9x for BERT-12 and 3.3x for DistilBERT with ONNX Runtime and VNNI ([Microsoft](https://opensource.microsoft.com/blog/2021/03/01/optimizing-bert-model-for-intel-cpu-cores-using-onnx-runtime-default-execution-provider/)); ONNX Runtime INT8 DistilBERT reached 2.76 ms per sample at sequence length 32 ([arXiv 2211.07715](https://arxiv.org/pdf/2211.07715)). The notes found no apples-to-apples FP32 versus INT8 benchmark for a hate-speech RoBERTa on x86, so our measured numbers are themselves a contribution.

## Challenger protocol

- **`microsoft/deberta-v3-base`.** Trained with the identical data manifest, recipe, seeds and step budget, then scored on Gates 1 to 4 and latency. Reference points: DeBERTa-v3-large reached 0.773 macro-F1 on Measuring Hate Speech with 1k gold examples ([target-aware augmentation](https://arxiv.org/html/2410.08053v1)); a DeBERTa model on tweet_eval reports 0.761 validation macro-F1 ([KoalaAI/HateSpeechDetector](https://huggingface.co/KoalaAI/HateSpeechDetector)); the notes found no reliable DeBERTa-v3 numbers on OLID or HatEval for 2024 to 2026. Promotion rule: the challenger replaces the champion only if it wins Gates 1 and 2 by more than the bootstrap interval, does not lose Gate 3, and keeps p95 under 50 ms after INT8.
- **Detoxify `unbiased`.** A roberta-base trained on Civil Comments with a bias-metric score of 93.74 against 94.73 for the top Kaggle ensemble, installed with `pip install detoxify`; its README warns that comments with swearing are likely flagged regardless of intent ([Detoxify README](https://github.com/unitaryai/detoxify)). It is the `harass_type` baseline: its insult, threat and identity_attack outputs are compared with our head on the Civil Comments test split and the own corpus using positive-class F1 per subtype. Use the pip package, not the HF weights, which "currently give different results" ([unitary/toxic-bert card](https://huggingface.co/unitary/toxic-bert)).

## Policy reasoner design

The system prompt is identical for every provider and is cached. Its sections, in order:

1. Role and output contract: answer with JSON only, no prose.
2. The full text of `policy/policy.md`, whose clauses are H1 to H5 (hate), R1 to R6 (harassment), O1 to O5 (offensive but never a violation) and E1 to E6 (exemptions), as defined in the [Moderation policy](08-moderation-policy.md). Putting the policy in context is what makes clause citation and retraining-free edits possible: a policy-grounded classifier reached HateCheck F1 0.988 and exempting a group correctly flipped 97.2 to 99.1% of its content without retraining ([Contextual Policy Engine](https://arxiv.org/html/2508.06204v1)), and policy changes took "minutes to hours" through a library versus "days to weeks" for retraining ([Class-RAG](https://arxiv.org/html/2410.14881v2)). The same paper warns that an incomplete or poorly written policy produces wrong classifications, so every policy edit requires a Gate 2 re-run.
3. A decision procedure that fixes the order of reasoning: first who is addressed and what the stance is (quoting, denouncing, reclaiming, replying to hate, which maps to E1 to E3), then the target group, then the clause, then severity from the clause's severity rule. The ordering follows evidence that LLM judges over-flag second-person address (Claude Haiku flagged 12% of non-toxic comments with no "you" but 51% of those with four or more, and showing the parent made it worse ([Yue and Vance](https://arxiv.org/abs/2610.23446))) and that explicit target-group information improves implicit-hate detection ([Pendzel et al.](https://arxiv.org/pdf/2311.09993)).
4. Few-shot examples: the policy's own paired examples per clause, plus HateXplain posts covering hate, offensive, normal and counter speech with the gold rationale tokens rewritten as one sentence and slurs replaced by `[slur]`. HateXplain rationales are a sound source because LLM rationales overlapped them at 60.4% Jaccard ([SHIELD](https://arxiv.org/html/2403.12403v2)). The number of shots is tuned, not assumed: chain-of-thought raised ChatGPT's HateXplain F1 from 0.82 to 0.87 while ten exemplars made it worse ([ChatGPT study](https://arxiv.org/html/2401.03346v1)), whereas eight shots raised a small model's F1 by 0.15 to 0.20 ([From BERT to Qwen](https://arxiv.org/html/2507.10468)); Phase 2 compares 0, 4 and 8 shots.
5. The strict JSON schema: `violation` (bool), `category` (hate, harassment, offensive, none), `target` (list from the target set), `severity` (0 to 3), `policy_clause` (an H or R clause when `violation` is true; an E or O clause, or `none`, otherwise), `rationale` (one sentence), `confidence` (0 to 1).

The user message packages `text_raw`, `text_norm`, the parent and root texts, a thread summary (reply count, depth, number of prior flagged replies, any active `pile_on` or `repeat_targeting` signal, which R5 and R6 depend on) and the fast tier's top target and band. Settings: temperature 0, 200 output tokens, two retries with backoff, pydantic validation (clause must exist in the loaded policy version, target subset of the set, E2 outputs capped at confidence 0.5 when membership is not inferable, as the policy requires), one repair prompt on failure, then fallback to the fast-tier decision. For `openai/gpt-oss-safeguard-20b` the harmony format is mandatory and reasoning effort is `low` in batch with `medium` as an ablation ([HF model card](https://huggingface.co/openai/gpt-oss-safeguard-20b)). Retrieval of prior moderated examples is deliberately not used in v1 because it lowered GPT-4's F1 from 0.866 to 0.833 ([GOSU.ai study](https://arxiv.org/abs/2510.17924)).

## Provider adapters

| Adapter | Model | Access and price per 1M tokens | Constraint | Role |
|---|---|---|---|---|
| `gpt_oss_safeguard` | `openai/gpt-oss-safeguard-20b` | Open weights, Apache 2.0, 21B parameters with 3.6B active, fits a 16 GB GPU ([HF card](https://huggingface.co/openai/gpt-oss-safeguard-20b)); Groq preview $0.17 input / $0.36 output ([Groq models](https://console.groq.com/docs/models)) | Groq Developer plan 3 requests per minute, 1,000 per day, 2K tokens per minute ([Groq rate limits](https://console.groq.com/docs/rate-limits)), so Groq is unusable live; run on a free Colab or Kaggle GPU in batch | Reproducible configuration for every reported experiment |
| `anthropic` | `claude-haiku-5-5` | $0.10 / $0.50 for prompts up to 100k tokens; batch 50% off; cache hits 0.1x input, 5-minute cache writes 1.25x; no free tier, $5 minimum credit; the 4.7+ tokenizer yields about 30% more tokens ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)) | Daily cost cap in the adapter | Live path |
| `openai` | `gpt-5-nano` | $0.05 / $0.40, cached input $0.005, batch $0.025 / $0.20 ([OpenAI pricing](https://developers.openai.com/api/docs/pricing)) | Daily cost cap | Live path alternative |

Keeping an open-weights adapter is deliberate: GPT-4o's accuracy and recall declined between two API releases in a Reddit moderation study ([Reddit SLM study](https://arxiv.org/html/2410.13155v2)). OpenAI's free `omni-moderation-latest` is used only as an evaluation reference because its taxonomy is fixed and its underlying model is upgraded without notice ([OpenAI moderation guide](https://developers.openai.com/api/docs/guides/moderation)).

Cost at 100,000 posts per day, using the notes' assumption of 300 input and 30 output tokens per post at list price:

| Option | $ per day | $ per month | Note |
|---|---|---|---|
| Self-hosted encoder on HF Space CPU Basic | 0 | 0 | About 3M posts per day capacity |
| `gpt-5-nano` | 2.70 | 81 | 1.35 with batch |
| `claude-haiku-5-5` | 4.50 | 135 | 2.25 with batch; cached policy prompt cuts input cost about tenfold |
| Groq `gpt-oss-20b` | 6.18 | 185 | 1,000 requests per day cap forces batching or self-hosting |

Source for all rows: the notes' arithmetic over the provider pages above ([OpenAI pricing](https://developers.openai.com/api/docs/pricing); [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing); [Groq models](https://console.groq.com/docs/models); [HF pricing](https://huggingface.co/pricing)). A cascade escalating 15% of posts to Haiku is about $0.70 per day by the same arithmetic.

## Cascade design and threshold sweep

The routing score is the maximum of `hate3.hate`, `toxic` and the `harass_type` probabilities; the threshold row is selected by the top `target`. Per-target thresholds are required because classifiers do not perform equally across targets ([arXiv 2410.10332](https://arxiv.org/abs/2410.10332)); per-target hate-F1 ranged from 0.485 for religion to 0.756 for sexuality before augmentation ([target-aware augmentation](https://arxiv.org/html/2410.08053v1)). A second trigger escalates any post whose top two `hate3` probabilities are within 0.15, following the argument that disagreement and decision risk are different uncertainties (abstract only, [Google Research](https://research.google/pubs/two-uncertainties-are-not-one-disagreement-versus-decision-risk-in-cheap-structured-content-moderation/)).

Sweep procedure, on dev sets only: grid the low threshold over 0.10 to 0.50 and the high threshold over 0.80 to 0.99 for each target; require `auto_label` precision of at least 0.95 and a pass-band recall loss of at most two points; record the escalation rate for each point. Pick two operating points for Gate 6: a cheap point targeting 10 to 20% escalation and an accurate point at no more than 40% (the Phase 2 exit gate). The strict Discord threshold is the point with dev precision of at least 0.99. Prior evidence: in GLiNER Guard a 147M encoder alone scored 66.2 F1 and an 8B LLM alone 85.8; escalating below 0.95 confidence sent 43% of traffic to the LLM and recovered 77.4, and 0.99 sent 62% and recovered 81.1, while the encoder served 51 to 54 requests per second against 1.3 for WildGuard ([GLiNER Guard](https://arxiv.org/html/2605.05277)); a second-stage LLM re-check on private messages cut false positives from 156 to 109 at unchanged recall ([DM harassment pipeline](https://arxiv.org/html/2512.14700)). Those results come from LLM-safety benchmarks and chat, not social-media hate data, so our sweep results are reported as findings.

## Baselines to run in Phase 0

1. `cardiffnlp/twitter-roberta-base-hate-latest` off the shelf with its binary head, reproducing the card's per-dataset numbers.
2. Detoxify `original` and `unbiased` ([Detoxify README](https://github.com/unitaryai/detoxify)).
3. `omni-moderation-latest` as the hosted reference: free, with harassment and hate categories and calibrated scores ([OpenAI moderation guide](https://developers.openai.com/api/docs/guides/moderation)); independent results give HateCheck F1 0.996 restricted to hate categories and 0.925 with all categories ([Contextual Policy Engine](https://arxiv.org/html/2508.06204v1)) but a 33.2% false-negative rate on ToxiGen ([Lost in Moderation](https://arxiv.org/html/2503.01623v1)).
4. A TF-IDF logistic regression as a sanity floor; Davidson's original logistic regression reached 0.90 overall F1 but only 0.44 hate-class precision ([Davidson et al.](https://ar5iv.labs.arxiv.org/html/1703.04009)).

All run through the `eval/` harness on the fixed splits; the Phase 0 exit gate is reproducing published numbers within a few points.

## Ablations for the write-up

| Ablation | Varies | Held fixed | Reported on |
|---|---|---|---|
| Encoder-only vs cascade (two thresholds) vs LLM-only | Routing | Model, prompt, policy version | Gates 1, 2, 4, 6 |
| With vs without `rationale` head | Head set | Data, recipe | Gate 1, explanation metrics, GMB bias; expect classification unchanged (0.687 with rationale supervision vs 0.674 without ([SRA](https://arxiv.org/html/2511.07065))) |
| With vs without augmentation (EDA; EDA plus LLM; plus obfuscation; plus DynaHate) | Training data | Recipe, seeds | Gates 1 to 4, adversarial suite |
| Shots 0, 4, 8 and reasoning effort low or medium | Prompt | Policy version | Gate 2, agreement with reviewers |
| Provider swap with identical prompt | Adapter | Prompt | Agreement rate, Gates 2 and 6 |
| Optional: LoRA-tuned small LLM | Model family | Data | Gates 1 and 4; a 4B model QLoRA-tuned on 36 datasets averaged 70.3 macro-F1 against 68.5 for the best published per-task systems after about a day on one H100 ([HIPPO](https://arxiv.org/html/2608.25605)), and a LoRA-tuned Llama-3.2-1B trained in 37 minutes on an A100-40GB ([JVLC 2025](https://ksiresearch.org/jvlc/journal/JVLC2025N3/JVLC081.pdf)); run only if GPU budget remains after Phase 4 |

## Experiment tracking

MLflow with a local SQLite backend in development and a shared server on the VPS. Experiments: `baseline`, `fast-tier`, `challenger`, `reasoner`, `cascade`, `ablation`. Run names follow `<model>__<manifest-short-hash>__s<seed>__<yyyymmdd>`. Tags: `phase`, `git_sha`, `dataset_manifest_sha`, `policy_version`, `threshold_config_version`. Metrics are prefixed by gate, for example `g1.hatexplain.macro_f1`, `g2.hatecheck.overall_acc`, `g2.hatecheck.F15`, `g3.jigsaw.bias_pm5`, `g6.cost_per_1k_usd`. Artifacts: config, ONNX file, thresholds YAML, confusion matrices, HateCheck per-functionality CSV, the draft model card. The registered model `fast-tier` carries aliases `champion` and `challenger`, and the audit `model_version` string is derived from the registered version plus the ONNX hash.

## Model card requirements

Every released model ships a card with: name and version; base checkpoint and licence (CC-BY-4.0 for the cardiffnlp base); training data manifest hashes, licences and known ambiguities, such as HateXplain's cc-by-4.0 tag versus MIT text ([HF card](https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain)), Davidson's unknown versus MIT ([HF card](https://huggingface.co/datasets/tdavidson/hate_speech_offensive)) and ToxiGen's unstated licence ([HF card](https://huggingface.co/datasets/toxigen/toxigen-data)); intended use (assistive labelling with review, never deletion); the label schema; all six gate results with confidence intervals; the HateCheck per-functionality table; subgroup AUCs and the AAE versus SAE comparison; cross-dataset and temporal drops; adversarial and drift results; cost and latency on named hardware; the policy version the reasoner was evaluated with; annotator agreement and aggregate attitudes for the own corpus; the de-identification statement; and the appeal route.
