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
