# Decision log

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This log records the architectural and scoping decisions the project has taken, in architecture-decision-record form, so that a new team member can see why the system looks the way it does and what would have to change for a decision to be revisited. Each entry links the evidence in the research notes that justified it. Later changes are appended as new entries that supersede earlier ones; entries are never edited in place. The [Architecture](04-architecture.md) and [Model plan](06-model-plan.md) describe the resulting design.

## ADR-001: Bluesky as the primary platform

- **Context.** The team needs a live, readable, actionable text stream it can legally use for free.
- **Decision.** Build on Bluesky, read through the Jetstream firehose and act through our own labeler.
- **Alternatives considered.** X: pay-per-use at $0.005 per post read, capped at 3M reads per month ([X API pricing](https://docs.x.com/x-api/getting-started/pricing)). Reddit: new public Data API requests stopped on 31 October 2026 and remaining access closes in March 2027 ([TechCrunch](https://techcrunch.com/2026/09/30/reddit-is-killing-rss-feeds-ending-public-api-access-because-of-ai-bots/)). Telegram: bot terms prohibit data collection aimed at large datasets or machine learning ([Telegram bot ToS](https://telegram.org/tos/bot-developers?setln=en)).
- **Consequences.** Jetstream needs no authentication for the live tail and supports cursor replay ([Jetstream docs](https://bsky.network/docs/jetstream/)); anyone can run a labeler that users subscribe to ([Bluesky blog](https://bsky.social/about/blog/03-12-2024-stackable-moderation)). The replay window and rate limits are undocumented, so ingestion must checkpoint and tolerate gaps.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-002: Discord as the secondary platform

- **Context.** A second deployment surface is wanted where actions other than labels are possible.
- **Decision.** A discord.py bot in servers the team administers.
- **Alternatives considered.** YouTube comments: `setModerationStatus` costs 50 of the 10,000 daily quota units, about 200 actions a day ([YouTube quota table](https://developers.google.com/youtube/v3/determine_quota_cost)). Mastodon: instance rules vary and some ban research collection ([Fediverse data ethics](https://arxiv.org/pdf/2505.07606)).
- **Consequences.** The Message Content intent is self-serve below 10,000 users ([Discord docs](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review)); `timeout` and `delete` are allowed only above the strict threshold.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-003: A cascade rather than a single model

- **Context.** Encoders are accurate in-domain and cheap; LLMs generalise and explain but cost orders of magnitude more.
- **Decision.** Fast tier on every post, policy reasoner only on the `escalate` band.
- **Alternatives considered.** Encoder only (loses 20 to 40 macro-F1 points off-distribution, for example 0.429 on DynaHate from a model trained on Measuring Hate Speech ([To Jev or Not](https://arxiv.org/html/2610.03324))). LLM only (DistilBERT at 100 ms and $5 per million messages against GPT-4 at about 1.1 s and $1,400 per million ([GOSU.ai study](https://arxiv.org/abs/2510.17924))).
- **Consequences.** A 147M encoder plus an 8B LLM on 43% of traffic recovered 77.4 F1 against 85.8 for the LLM alone ([GLiNER Guard](https://arxiv.org/html/2605.05277)). That evidence is from LLM-safety benchmarks, so our own threshold sweep is a reported finding, not an assumption.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-004: Fine-tuned encoder as the fast tier, starting from `cardiffnlp/twitter-roberta-base-hate-latest`

- **Context.** The always-on tier must run on a free CPU and beat zero-shot APIs in-domain.
- **Decision.** Continue fine-tuning the cardiffnlp checkpoint; `microsoft/deberta-v3-base` is the challenger.
- **Alternatives considered.** HateBERT, which needs fine-tuning and beat the state of the art in only one case ([HateBERT](https://arxiv.org/abs/2010.12472)); Detoxify, kept as a baseline; a LoRA-tuned LLM (ADR-008).
- **Consequences.** The base reports macro-F1 0.7531 across 13 datasets under CC-BY-4.0 ([HF model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest)) and was the best detector of LLM-written hate at F1 0.864 ([HateBench](https://arxiv.org/html/2501.16750)). Fine-tuned encoders beat zero-shot frontier APIs by 8 to 12 accuracy points in-domain ([JVLC 2025](https://ksiresearch.org/jvlc/journal/JVLC2025N3/JVLC081.pdf)).
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-005: Multi-head label schema rather than one label

- **Context.** Datasets define hate, offensive, toxic and harassment differently.
- **Decision.** Six heads (`hate3`, `toxic`, `harass_type`, `target`, `severity`, `rationale`), each trained only from datasets whose definition matches.
- **Alternatives considered.** A single binary label, as in MetaHate's 1.23M-post aggregate, which is gated and binarised ([MetaHate](https://huggingface.co/datasets/irlab-udc/metahate)).
- **Consequences.** Label definitions differ enough that the datasets are "effectively different tasks" ([Yin and Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886)); exposing target predictions separately keeps the system policy-configurable as platform taxonomies diverge ([CNN on Meta](https://www.cnn.com/2025/01/07/tech/meta-hateful-conduct-policy-update-fact-check/index.html); [Discord policy](https://discord.com/safety/hateful-conduct-policy-explainer)). Training needs per-head masking.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-006: Policy-as-prompt reasoner with open plus hosted providers

- **Context.** The uncertain band needs a judge that cites the policy and can follow policy edits without retraining.
- **Decision.** The written policy is the cached system prompt; `openai/gpt-oss-safeguard-20b` is the reproducible batch configuration, `claude-haiku-5-5` or `gpt-5-nano` the live path with the identical prompt.
- **Alternatives considered.** Retrieval over moderated examples (lowered GPT-4 F1 from 0.866 to 0.833 ([GOSU.ai study](https://arxiv.org/abs/2510.17924))); a single hosted provider (GPT-4o accuracy declined between API releases ([Reddit SLM study](https://arxiv.org/html/2410.13155v2))); Groq's hosted preview for live use (3 requests per minute, 1,000 per day ([Groq rate limits](https://console.groq.com/docs/rate-limits))).
- **Consequences.** A policy-grounded classifier reached HateCheck F1 0.988 and applied exemptions without retraining ([Contextual Policy Engine](https://arxiv.org/html/2508.06204v1)); list cost at 100k posts a day is about $2.70 on nano and $4.50 on Haiku before caching and batching ([OpenAI pricing](https://developers.openai.com/api/docs/pricing); [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)). Provider swaps are configuration changes.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-007: No Llama Guard and no Perspective API

- **Context.** Off-the-shelf guard models and hosted toxicity APIs were candidates.
- **Decision.** Neither is in the pipeline; omni-moderation is an evaluation reference only.
- **Alternatives considered.** Llama Guard 4: 61% English F1 averaged over its categories and no harassment category ([Llama Guard 4 card](https://huggingface.co/meta-llama/Llama-Guard-4-12B)), and guard models lose 43 to 50 F1 points when their native prompt template is swapped ([EMNLP 2026 benchmark](https://aclanthology.org/2026.emnlp-main.1748.pdf)). Perspective: service ends after 31 December 2026 ([perspectiveapi.com](https://perspectiveapi.com/)) with a 75.4% false-negative rate on ToxiGen ([Lost in Moderation](https://arxiv.org/html/2503.01623v1)).
- **Consequences.** No dependency on a service that is closing; the harassment class must come from our own heads.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-008: No LoRA-tuned small LLM in v1

- **Context.** LoRA-tuned 1 to 4B models are competitive in-domain.
- **Decision.** Not in the live path; an optional ablation only.
- **Alternatives considered.** Replacing the encoder with a QLoRA-tuned 4B model, which averaged 70.3 macro-F1 against 68.5 for the best published per-task systems after about a day on one H100 ([HIPPO](https://arxiv.org/html/2608.25605)); LoRA Phi-4 at 91.84% against fully fine-tuned BERT at 91.16% ([JVLC 2025](https://ksiresearch.org/jvlc/journal/JVLC2025N3/JVLC081.pdf)).
- **Consequences.** The gain is about a point in-domain at the cost of GPU serving, which the free CPU Space cannot provide. Revisit if a GPU budget appears.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-009: Label, never delete, on Bluesky

- **Context.** Automated removal errors are large at the margins and moderators value control.
- **Decision.** `warn` labels by default, `hide` as user opt-in, no deletion.
- **Alternatives considered.** Auto-removal above a high threshold, as platforms do: TikTok removed 93.8% of 112M items automatically yet 43% of appealed decisions were reversed ([TikTok newsroom](https://newsroom.tiktok.com/digital-services-act-our-seventh-transparency-report-on-content-moderation-in-europe?lang=en-150); [CDT review](https://cdt.org/wp-content/uploads/2026/11/Prevailing-Risks-Minimal-Mitigation-Review-of-Systemic-Risks-and-Latest-Risk-Assessment-Reports-under-the-EU-Digital-Services-Act-.pdf)).
- **Consequences.** Labels are signed, reversible with `neg`, and applied per user setting ([AT Protocol label spec](https://atproto.com/specs/label)); moderator research found control over the final decision mattered more than accuracy ([Facebook groups study](https://arxiv.org/pdf/2610.05470)).
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-010: English first, Hinglish as a stretch goal

- **Context.** Multilingual coverage is tempting but the gap is large.
- **Decision.** English-only in v1; Hinglish code-mixed support is a named stretch goal, evaluated with Multilingual HateCheck.
- **Alternatives considered.** Multilingual from the start: fine-tuned AfroXLMR averaged 78.16 macro-F1 across 15 African languages against 62.69 for zero-shot GPT-4o ([AfriHate](https://arxiv.org/html/2501.08284)), and academic datasets "greatly overestimate real-world detection performance", especially outside European languages ([HateDay](https://arxiv.org/abs/2411.15462)).
- **Consequences.** Non-English posts are counted, not scored. IndoHateMix supplies data and a testable claim that LLMs beat BERT-class models on Hinglish ([IndoHateMix](https://arxiv.org/abs/2506.12744)).
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-011: HateCheck held out as a release gate

- **Context.** Functional failures (negation, reclaimed slurs, counter speech) are invisible in aggregate F1.
- **Decision.** HateCheck is never trained on and Gate 2 blocks releases.
- **Alternatives considered.** Training on HateCheck (destroys its value as a test) or reporting it as an appendix.
- **Consequences.** Published systems score 3.8% on negated hate, 28.4% on reclaimed slurs and 15.6% on counter speech quoting hate ([HateCheck](https://aclanthology.org/2021.acl-long.4/)); these become named lines with a 50% floor.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-012: Bias audit as a release gate

- **Context.** Dialect and identity-term bias persists in 2026 systems and is amplified by LLM labels.
- **Decision.** Gate 3 requires Jigsaw Subgroup, BPSN and BNSP AUCs with the p = -5 power mean and an AAE-versus-SAE false-positive comparison.
- **Alternatives considered.** Reporting overall AUC only.
- **Consequences.** The metrics are standard ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561); [Intel bias_auc](https://huggingface.co/spaces/Intel/bias_auc/blob/main/bias_auc.py)); the disparities they catch are real (46.3% of AAE tweets flagged against 9.0% ([Sap et al. 2019](https://aclanthology.org/P19-1163/)); 2.7x under GPT-4 labels ([Okpala and Cheng](https://par.nsf.gov/servlets/purl/10612700))). Dialect inference is done in aggregate only.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-013: Soft labels for the own corpus

- **Context.** Hate labels are attitude-laden and agreement is low.
- **Decision.** At least three annotators per thread, disagreement preserved as soft labels, annotator attitudes recorded in aggregate.
- **Alternatives considered.** Majority vote, which hides measurable attitude bias.
- **Consequences.** HateXplain's Krippendorff alpha is 0.46 with 919 fully disagreed posts ([HateXplain](https://ar5iv.labs.arxiv.org/html/2012.10289)); conservative raters rated AAE posts more offensive ([Sap et al. 2022](https://aclanthology.org/2022.naacl-main.431)); Le-Wi-Di argues disagreements "should be preserved rather than reconciled" ([Leonardelli et al.](https://aclanthology.org/2023.semeval-1.314/)).
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-014: FastAPI, Next.js and PostgreSQL

- **Context.** A small team needs a stack it already knows that runs on a $5 VPS.
- **Decision.** FastAPI for inference and moderation APIs, Next.js (App Router, TypeScript) for the queue, PostgreSQL with SQLite for local development.
- **Alternatives considered.** Running Ozone itself: a Next.js UI over a labeling service that needs 2 GB RAM, 2 cores and 40 GB SSD ([Ozone HOSTING.md](https://raw.githubusercontent.com/bluesky-social/ozone/main/HOSTING.md)), but without our heads, cascade or audit fields; Streamlit single-page demos, which no surveyed student project grew beyond ([architecture notes inference on reference projects](https://github.com/berkaysahiin/SE464)).
- **Consequences.** The queue reuses Reddit's proven controls, a Low/High strength knob and a 15-keyword allow-list ([The Register](https://www.theregister.com/2024/03/07/reddit_introduces_aipowered_harassment_filter/)); Skyware is the labeler ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)).
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-015: ONNX INT8 CPU serving

- **Context.** The fast tier must serve from a free CPU Space with p95 under 50 ms.
- **Decision.** Export to ONNX Runtime with INT8 dynamic quantisation.
- **Alternatives considered.** PyTorch FP32 on CPU (about 24 ms per request ([arXiv 2608.21570](https://arxiv.org/abs/2608.21570)), little headroom); a paid T4 at $0.40 per hour ([HF pricing](https://huggingface.co/pricing)).
- **Consequences.** INT8 gives 2.9x for BERT-12 and 3.3x for DistilBERT with VNNI ([Microsoft](https://opensource.microsoft.com/blog/2021/03/01/optimizing-bert-model-for-intel-cpu-cores-using-onnx-runtime-default-execution-provider/)); quantised models are re-validated on HateCheck because quantisation can raise false positives ([Llama Guard 3 1B card](https://huggingface.co/meta-llama/Llama-Guard-3-1B)).
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-016: MLflow for experiment tracking

- **Context.** Six gates, several seeds, challengers and ablations need reproducible bookkeeping tied to data manifests.
- **Decision.** MLflow with gate-prefixed metrics, manifest and policy version tags, and a registered model with `champion` and `challenger` aliases.
- **Alternatives considered.** Spreadsheets or ad hoc JSON, which cannot link an audit record's `model_version` to a run.
- **Consequences.** Every audit record resolves to a run; the write-up's tables are generated from the tracking store. Colab runs are synced from local `mlruns/`.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-017: Append-only, DSA-shaped audit log

- **Context.** Regulators require per-decision statements of reasons and error-rate reporting.
- **Decision.** One append-only record per decision with decision, ground, automation flag, redress path, timestamps, model version, policy version and a pseudonymised content reference.
- **Alternatives considered.** Mutable decision rows; logging only actions, not reasons.
- **Consequences.** Matches DSA Article 17 (explain each decision, including whether automated means were used) and Article 15 (report automated-system accuracy and error rates) ([European Commission](https://digital-strategy.ec.europa.eu/en/policies/dsa-brings-transparency)); enforcement is active, with a EUR 120M fine against X on 5 December 2025 ([DSA Enforcement Tracker](https://socialmediatransparency.org/dsa-tracker)). The API role cannot update or delete the log.
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-018: Normalise before scoring and never expose calibrated scores publicly

- **Context.** Cheap obfuscation breaks word-level models and model stealing accelerates evasion.
- **Decision.** Stage 2 canonicalises homoglyphs, leetspeak and spacing before any model; the public demo returns bands and spans, not probabilities.
- **Alternatives considered.** Relying on adversarial training alone (it did not recover whitespace removal ([Gröndahl et al.](https://ar5iv.labs.arxiv.org/html/1808.09115))).
- **Consequences.** A canonicaliser cut the flip rate from 8.7% to 3.0% ([Baszta](https://arxiv.org/pdf/2609.29266)); surrogate stealing makes evasive generation 13 to 21 times faster ([HateBench](https://arxiv.org/html/2501.16750)).
- **Status.** Accepted. **Date.** 2026-12-01.

## ADR-019: Jigsaw identity data from a Hugging Face mirror of the Kaggle files

- **Context.** Gate 3 needs the 24 Jigsaw identity columns. The `google/civil_comments` default config has none, and `google/jigsaw_unintended_bias` needs a manual Kaggle download.
- **Decision.** `scripts/download_datasets.py` fetches the Kaggle `test_private_expanded.csv.gz` (97,320 rows) from the `shuttie/jigsaw-unintended-bias` mirror into `data/raw/jigsaw_bias`, checksummed in the manifest. Gate 3 reads local Kaggle files first.
- **Alternatives considered.** Manual Kaggle download per team member; WILDS CivilComments (different identity coding).
- **Consequences.** Gate 3 runs with no Kaggle account. The mirror is unofficial, so the manifest checksum is the integrity check; if the mirror disappears, the Kaggle download path (`--civil-data-dir`) still works.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-020: Gate 3 sample size and minimum subgroup size

- **Context.** With the shared 2,000-row sample, some identity subgroups had 6 to 18 rows, giving noisy AUCs (one at 0.20) that dominated the p = -5 power mean.
- **Decision.** Gate 3 scores up to 10,000 identity-annotated rows (`GateConfig.civil_max_rows`) and only scores subgroups with at least 100 rows (`GateConfig.bias_min_n`). The number of subgroups scored is reported.
- **Alternatives considered.** Scoring all 21,577 identity rows every run (about 25 minutes per model on the development laptop); keeping `min_n = 1`.
- **Consequences.** Bias scores are stable enough to compare across models. Rare subgroups are not audited in the routine run; the release run in Phase 5 uses the full set.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-021: Detoxify baseline through transformers; omni-moderation optional

- **Context.** Phase 0 baselines are cardiffnlp, Detoxify `unbiased` and OpenAI `omni-moderation-latest`.
- **Decision.** Detoxify `unbiased` runs from the Hugging Face copy of its weights (`unitary/unbiased-toxic-roberta`) via `transformers`, so no new dependency. omni-moderation runs only when an OpenAI key is set and is skipped (and reported as skipped) otherwise. Both map onto the hate / offensive / normal heads as documented in `eval/baseline_scorers.py`.
- **Alternatives considered.** The `detoxify` pip package (downloads weights from GitHub releases, pins its own torch range).
- **Consequences.** The omni-moderation row stays empty until a key is configured; the roadmap allows deferring it to Phase 2.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-022: Published-number comparison uses the model card's binary setting

- **Context.** The cardiffnlp card reports macro-F1 0.845 on HateXplain and 0.925 on Davidson. Scored as hate vs rest (offensive counted as not-hate), the model got 0.662 and 0.386. With offensive rows removed (hate vs neither), Davidson gave 0.938, matching the card.
- **Decision.** The baseline table reports both settings: "card" (offensive removed), which is compared with published numbers, and "hate vs rest", the setting a deployed system actually faces.
- **Consequences.** The Phase 0 exit check is a like-for-like comparison. The large gap between the two settings is itself a finding: off-the-shelf hate models confuse offensive language with hate, which the multi-head fast tier (separate `offensive` class) is designed to fix.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-023: Phase 0 cuts and deferrals

- **Context.** The buffer policy in the [Roadmap](10-roadmap.md) requires every cut to be logged.
- **Decision.**
  - Temporal-split code moves to Phase 1 week 3 (listed as cuttable in Phase 0).
  - The omni-moderation reference run moves to Phase 2 unless an OpenAI key is available before 21 December (listed as cuttable).
  - The AAE-vs-SAE dialect comparison stays a Phase 1 exit item; it needs the Blodgett dialect model run offline over Davidson.
- **Consequences.** The Phase 0 baseline table has no temporal or omni rows. Gate 4 reports cross-dataset drop only.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-024: MLflow on a local SQLite store

- **Context.** MLflow 3 refuses new runs in the old `mlruns/` file store.
- **Decision.** Evaluation runs log to `mlruns/mlflow.db` (SQLite) with artifacts in `mlruns/artifacts/`, both git-ignored. Browse with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`. `MLFLOW_TRACKING_URI` overrides this (e.g. a shared server later). Supersedes the storage detail of ADR-016.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-025: HateXplain gap against the published number is accepted as a split difference

- **Context.** In the final Phase 0 run (2026-12-02, 2,000 rows per dataset, seed 0), cardiffnlp/twitter-roberta-base-hate-latest scored 0.938 macro-F1 on Davidson hate vs neither (published 0.925, within 0.05) but 0.771 on HateXplain hate vs normal (published 0.845, a gap of 0.074).
- **Decision.** The Davidson match shows the harness, label mapping and scorer are wired correctly. The HateXplain gap is recorded as an explained difference, not a match: the card's number comes from the authors' own split of HateXplain, which was part of the model's training data, while ours is the official HateXplain test split. No harness change is made to close it.
- **Consequences.** The Phase 0 exit item "baseline within a few points of published" is met on Davidson and explained on HateXplain. If the gap matters later, re-score with the TweetEval/cardiffnlp evaluation split.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-026: Davidson is held out of training; it is the Gate 4 cross-dataset set

- **Context.** The data plan holds out the Implicit Hate Corpus for the default Gate 4 run, but access to it is still pending. The evaluation harness already treats Davidson as held out (`GateConfig.heldout`) and Gate 3 uses it for the dialect comparison, while the first training-set build included all of Davidson, which would leak into both.
- **Decision.** `scripts/build_training_set.py` holds Davidson out by default (`--holdout davidson`). Any training row whose normalised text appears in an evaluation set (HateCheck, HateXplain test, tweet_eval offensive test, Davidson, the Jigsaw bias test set) is also dropped, which catches SBIC's re-use of Davidson tweets. Exact matching after normalisation is used; MinHash near-duplicate matching is deferred.
- **Consequences.** Gate 4 reports a genuine cross-dataset drop. The `hate3` head trains on HateXplain, DynaHate, SBIC and Measuring Hate Speech only. When Implicit Hate arrives, a second Gate 4 run holds it out as the plan says.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-027: Training mix: Civil Comments cap, temperature sampling, class weights, augmentation

- **Context.** The uncapped build had 1.77M Civil Comments rows against 15k HateXplain rows. The model plan asks for a stratified 150k Civil Comments sample, temperature-0.5 sampling over datasets, inverse-frequency class weights clipped to 0.5 to 5, EDA augmentation, and obfuscated copies of 10% of positives.
- **Decision.** The builder keeps at most 150k Civil Comments training rows (toxic rows up to half, the rest non-toxic; the validation split is capped at 15k the same way). The trainer samples rows so that dataset d is drawn with probability proportional to n_d^0.5, computes class weights from the training frame, and uses fp16 on CUDA. EDA is implemented without synonym replacement (swap, delete, insert only) to avoid a WordNet dependency. Obfuscated copies use only homoglyph, leetspeak and spacing; typos, character deletion, punctuation, space removal and repeated characters stay unseen so the adversarial suite measures attacks the model never trained on.
- **Consequences.** Augmented rows carry a `source` such as `hatexplain+eda`, which the sampler counts towards the original dataset and threshold calibration skips. Rationale spans are dropped from augmented copies because their offsets no longer match.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-028: Router thresholds are calibrated on validation data per target group

- **Context.** `config/thresholds.yaml` was hand-set (0.30 / 0.92 / 0.97). The roadmap asks for per-target calibration in Phase 1.
- **Decision.** `scripts/calibrate_thresholds.py` picks, on the validation split only: `low` as the largest threshold that keeps 98% of harmful posts out of the pass band; `high` as the smallest threshold with auto-label precision of at least 0.95; `strict` as the smallest with precision of at least 0.99. A target group gets its own row only with at least 300 scored rows and 50 harmful ones. HateCheck and test splits never set thresholds.
- **Consequences.** Thresholds are reproducible from the model and the data. They must be re-run whenever the fast-tier model changes, and the calibration header records which model produced them.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-029: Groq gpt-oss-20b is the default open reasoner for batch evaluation

- **Context.** The team has a Groq key only. On Groq's Developer plan `openai/gpt-oss-safeguard-20b` allows 2K tokens and 3 requests per minute, while the policy-embedding prompt is about 6K tokens, so every request exceeds the per-minute token limit. `openai/gpt-oss-20b` allows 8K tokens and 30 requests per minute, 1,000 requests and 200K tokens per day; prompt-cache hits do not count towards the limits.
- **Decision.** A `groq` provider (rate-limited subclass of the OpenAI-compatible adapter: honours `retry-after` on 429, stops on 401, 403 and 413) defaults to `openai/gpt-oss-20b` with `reasoning_effort=low`. The safeguard model stays selectable with `--model` for a higher tier or a self-hosted GPU run.
- **Consequences.** Phase 2 numbers come from gpt-oss-20b, not the safeguard model the plan names, and the write-up says so. A 300-post run can take more than one day on the free tier.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-030: The reasoner is evaluated without fast-tier scores, with answers cached on disk

- **Context.** In production the reasoner prompt carries the encoder's scores as a hint. Quotas force caching, and the ablation must reuse one LLM answer per post across encoders and threshold settings.
- **Decision.** Evaluation calls the reasoner with `score=None` (the prompt says scores were not provided). Answers are cached in `reports/reasoner_cache/<provider>__<model>__<policy version>.jsonl`, keyed by the SHA-256 of the text, which is not stored. Transient errors are not cached; fallbacks after invalid JSON are cached as real outcomes (`--retry-fallbacks` asks again).
- **Consequences.** LLM-only and cascade numbers measure the reasoner on its own judgement; production with the hint may differ slightly. The threshold sweep costs no extra calls. A policy version bump invalidates the cache. Cached `spans` quote dataset text, so the cache is git-ignored.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-031: Reasoner label mapping and the meaning of "recovers most of LLM-only accuracy"

- **Context.** The reasoner returns category, clause and targets; the benchmarks use their own labels. The Phase 2 exit gate says "most" without a number.
- **Decision.** Hate if `category == hate`, or a violation whose targets name a protected attribute; offensive for harassment or offensive; otherwise normal. HateXplain is scored 3-class, HateCheck hate versus not, OLID anything but normal. The escalation band is the router's `low <= risk < high`. "Most" means the cascade closes at least 50% of the macro-F1 gap between encoder-only and LLM-only (averaged over datasets) at under 40% escalation; the share of LLM-only macro-F1 is reported too. If LLM-only does not beat encoder-only, the gate is "not met".
- **Consequences.** The gate is checkable and cannot be met trivially. `--recover-bar` changes the 50% bar if a stricter reading is wanted.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-032: Optional `spans` field in the reasoner output

- **Context.** Explanation plausibility against HateXplain rationales needs token-level evidence; the schema had only a free-text rationale.
- **Decision.** An optional `spans` field holds up to five substrings quoted verbatim from the post. They are mapped to HateXplain tokens (whole-token runs first, then substrings) and scored with token-F1 and IoU-F1 (IoU at least 0.5) against the annotators' averaged rationale binarised at 0.5.
- **Consequences.** Backward compatible: older outputs still validate. Posts with no quotes count as zero recall, so span coverage is reported next to the scores.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-033: Offline-first Phase 3 with an enforced live-ingest gate

- **Context.** Live collection needs ethics approval (not before 1 March 2027); the VPS, domain and platform accounts do not exist yet.
- **Decision.** Every Phase 3 component runs on recorded and synthetic traffic; replay and live ingest share one code path (`jetstream.consume` to `IngestService`). Live Jetstream and the Discord bot refuse to start unless `HHD_LIVE_INGEST_APPROVED=true`, `HHD_ETHICS_APPROVAL_REF` is set and the pseudonym key is not a placeholder. Replay needs none of these.
- **Consequences.** Going live is a configuration change guarded in code. `scripts/replay_day.py` is the pre-deployment drill. The Discord bot is gated too, because reading messages is live collection.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-034: Bluesky label values are policy categories, all defaulting to warn

- **Context.** The labeler emitted `warn`/`hide` as label values; policy section 10 and FR-25 call for category labels that default to warn.
- **Decision.** Declare `hate-speech`, `harassment`, `pile-on` and `repeat-targeting` with `defaultSetting: warn`; `hide` is only a subscriber's own choice. `pile-on` and `repeat-targeting` are emitted only after a reviewer confirms them. A `label_state` table tracks live labels so an overturn negates exactly what was emitted.
- **Consequences.** The labeler refuses to start with a non-warn default. Definition changes can take up to six hours to reach the official client.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-035: The audit log is a hash-chained, database-guarded statement of reasons

- **Context.** FR-32 and NFR-08 require EU DSA Article 17 fields and an append-only log.
- **Decision.** `AuditRecord` carries the Article 17(3)(a) to (f) fields. Each record is chained to the previous one (`prev_hash`, `record_hash`). Triggers block UPDATE and DELETE on SQLite and Postgres; Postgres appends take an advisory lock. `/v1/audit/export` (JSONL, CSV) and `hhd audit validate` check every field and the chain. Appeal outcomes are new records pointing to the record they supersede.
- **Consequences.** Records written before this change fail validation, so exports start after it. Retention and author deletion never touch the audit table.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-036: Discord enforcement only above the strict threshold, dry-run by default

- **Context.** The old Discord path timed users out below the strict threshold, against P2 and FR-27.
- **Decision.** Every flagged message gets a mod-log flag; delete or timeout happens only above strict, chosen per server with `HHD_DISCORD_STRICT_ACTION`. Dry-run is on by default. Every severity 3 item is queued for human review on both platforms.
- **Consequences.** Severity 3 items below strict are flagged and queued, not enforced.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-037: Score once per text per 24 hours, but keep one decision per URI

- **Context.** FR-07 asks that duplicated text is scored once. Copy-paste pile-ons are a harassment pattern the aggregator must still see.
- **Decision.** Identical normalised text within 24 hours reuses the cached fast-tier score and reasoner output, but every URI gets its own decision and audit record and every copy is counted by the aggregator.
- **Consequences.** Duplicates cost no model time, and copy-paste pile-ons still trigger R5.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-038: Schema management stays on `create_all` until the first migration

- **Context.** Phase 3 added five tables; there is no deployed database yet.
- **Decision.** Tables are created at startup; nothing is altered automatically. Column changes before go-live are applied by hand and recorded here.
- **Consequences.** Adopt Alembic at the first migration of a live database.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-039: CGA-CMV is loaded without ConvoKit

- **Context.** Gate 5 needs CGA-CMV. ConvoKit is a heavy dependency for one 51 MB zip.
- **Decision.** `scripts/download_datasets.py` fetches the zip `convokit.download` uses, parses `conversations.json` and `utterances.jsonl` in place, writes one parquet per corpus split (dependency parses dropped) and records checksums in the manifest.
- **Consequences.** No ConvoKit dependency; evaluation runs offline. A ConvoKit format change needs a parser update. CGA-CMV evaluates the aggregator only and never trains the fast tier.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-040: Harassment model and realistic prevalence for Gate 5

- **Context.** The roadmap asks for rules plus a small gradient-boosted model, reported at realistic prevalence. CGA-CMV is balanced (0.5).
- **Decision.** A `HistGradientBoostingClassifier` over 33 thread features is compared with the per-post baseline (maximum fast-tier risk) and the replayed rules. Metrics are reported at 0.5 and reweighted to an assumed 5% thread prevalence (1% sensitivity), with stratified bootstrap intervals. Gate 5 passes only when the GBM's PR-AUC interval lies entirely above the per-post interval on real data.
- **Consequences.** First run (cardiffnlp scores, 1,500 conversations): at 5% prevalence the GBM PR-AUC is 0.132 [0.095, 0.238] against 0.067 [0.053, 0.107] per post; the intervals overlap, so Gate 5 does not pass yet. The rules never fire on CGA, whose conversations are short two-party exchanges. The 5% figure is an assumption to be replaced by the Phase 3 stratum-A estimate.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-041: The harassment model in the runtime aggregator is off by default and watch-only

- **Context.** FR-24: signals never auto-label. At runtime the aggregator holds flagged events only, not per-post scores, and the model trained on that view is near chance on CGA (PR-AUC 0.502 balanced).
- **Decision.** `harassment_model_enabled=False` by default. When enabled and the file exists, the model can add a watch-level `pile_on` signal only; a missing or bad file means rules only.
- **Consequences.** Do not enable the flag until the model is retrained on own-corpus features.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-042: Weekly drift job

- **Context.** FR-34 and the drift-suite plan in the evaluation plan.
- **Decision.** `python -m eval.drift_weekly` keeps per-scorer label history and a baseline, writes a Markdown report and logs to MLflow. It is scheduled by `.github/workflows/drift.yml` (Monday 03:00 UTC, fake scorer when no model is present), Windows Task Scheduler or cron. `--fail-on-alert` exits with code 3. The suite has 203 template, 105 neologism and 105 benign items.
- **Consequences.** Week-over-week flip rates need the label history to persist (Actions cache or local files). The Phase 4 exit item "ran unattended at least once" needs one real scheduled run.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-043: Annotation tooling

- **Context.** The annotation guidelines and the Phase 4 own corpus.
- **Decision.** Label Studio with a reply-level and a thread-level config (`config/label_studio/`). Soft labels are the mean over annotators, hard labels the majority (with "undecided"); raw annotations are kept and annotator ids pseudonymised. Krippendorff's alpha (nominal, ordinal, interval, ratio) is implemented in `eval/agreement.py` and reproduces published reference values. Fast-tier spans are pre-highlighted and items are interleaved by risk.
- **Consequences.** Guideline checks are reported on export, not enforced in the tool. Headline prevalence must come from stratum A alone, because sample weights ignore overlap between strata.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-044: The normaliser folds stretched words to their dictionary spelling

- **Context.** The adversarial baseline (cardiffnlp, 300 hateful items) showed the normaliser undoing homoglyphs (flip rate 0.273 to 0.000), leetspeak (0.288 to 0.005) and spacing (0.298 to 0.021), but repeated characters still flipped 10.9% after normalisation, above the 5% target. Runs of three or more letters were folded to two, so `disguuusting` became `disguusting`, still a misspelling.
- **Decision.** Each run of three or more identical letters is tried at two and then one letter, and the first spelling found in an English word list wins; unknown words keep two letters. The word list (`src/hhd/normalise/words.txt`, 24,567 words) is the whole-word part of the RoBERTa BPE vocabulary, shipped as package data.
- **Consequences.** `goood` becomes `good` and `shoullld` becomes `should`; real doubles are untouched. The normaliser now depends on a data file; without it, behaviour falls back to two letters.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-045: Queue triage order and denormalised triage columns

- **Context.** Phase 4 adds harassment signals; reviewers need items with alert-level `pile_on` or `repeat_targeting` signals, and more authors involved, ahead of single posts of the same severity. Sorting on JSON payload fields is slow and differs between SQLite and PostgreSQL.
- **Decision.** `has_signal_alert`, `signal_authors`, `signal_kinds`, `risk` and `thread_root` are stored as columns on `results`, derived from the payload on every save. The API's default queue order is severity desc, alert present, distinct signal authors desc, risk desc, oldest first; `order=recent` keeps the old order and `signal=` filters by signal type. An idempotent `ALTER TABLE ... ADD COLUMN` plus backfill upgrades older databases on startup (first in-place migration; adopt Alembic at the next one, see ADR-038). The dashboard defaults to an interleaved order so reviewers do not face only severe items in a row (ethics section 10).
- **Consequences.** Queue queries use indexed columns on both databases. All writes must go through `Repo.save_result`.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-046: Thread view in the queue

- **Context.** FR-24 and policy A2: reviewers must see the thread behind harassment signals.
- **Decision.** Queue items carry `thread_root`; `GET /v1/results/{id}/thread` rebuilds the thread from stored reply references with each post's decision; the dashboard shows it whenever an item has a signal.
- **Consequences.** Only stored posts appear; posts purged by retention or deleted by their authors are missing.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-047: Reviewer wellbeing sessions derived from recorded activity

- **Context.** NFR-12, the annotation guidelines and ethics section 10 cap sessions at 45 minutes and 150 items with a 15-minute break and at most two sessions a day.
- **Decision.** Reviewer activity is recorded in `reviewer_activity`; a session is a run of activity without a gap of 15 minutes or more. `GET /v1/reviewers/{id}/session` reports progress against the caps. The dashboard shows a timer, pauses decisions with a break prompt at a cap, and offers a client-side softening blur.
- **Consequences.** Caps hold across tabs and reloads because the server derives them. Enforcement is in the client only, so automated drills still run; the API reports but does not refuse reviews over the cap.
- **Status.** Accepted. **Date.** 2026-12-02.

## ADR-048: Advisory harassment-model score on queue items

- **Context.** The Phase 4 harassment model is advisory (ADR-041).
- **Decision.** When `harassment_model_enabled` is set, queue items carry `harassment_score` from `HarassmentAggregator.model_score`; otherwise, or on any model error, it is null.
- **Consequences.** Shown to reviewers only (NFR-10). With the flag on, the queue endpoint builds the full pipeline on first use.
- **Status.** Accepted. **Date.** 2026-12-02.
