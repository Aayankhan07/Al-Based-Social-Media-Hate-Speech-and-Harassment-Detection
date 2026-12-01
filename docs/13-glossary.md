# Glossary

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This glossary defines, in one or two sentences each, the technical terms, metrics, datasets, models, platform concepts, regulatory terms and project-specific names used across the documentation set, so that a new team member can read any other document without guessing. Entries are alphabetical; project-specific names that must be used exactly (stages, heads, bands, gates, phases) are given in the fixed form from the [Project charter](01-project-charter.md). Where an entry carries a number, the number links to its source; the [Literature review](02-literature-review.md) has the fuller context.

## Entries

**AAE (African-American English).** A variety of English whose surface markers correlate with higher toxicity scores in several datasets; a classifier trained on Davidson's data labelled 46.3% of AAE tweets offensive versus 9.0% of white-aligned tweets ([Sap et al. 2019](https://aclanthology.org/P19-1163/)). Gate 3 compares AAE and SAE false-positive rates.

**Action and review (Stage 7).** The pipeline stage that emits Bluesky labels or Discord actions and feeds the review queue, where reviewers confirm, overturn or appeal decisions and their decisions are written back to the training store.

**AT Protocol.** The open protocol under Bluesky, in which posts, labels and labeler declarations are signed records addressed by `at://` URIs and DIDs ([AT Protocol label spec](https://atproto.com/specs/label)).

**Audit log and monitoring (Stage 8).** The append-only store with one record per decision, shaped after DSA Article 17, plus the weekly metric reports computed from it.

**AUROC.** Area under the receiver operating characteristic curve, a threshold-free measure of how well scores rank positives above negatives; the standard Jigsaw-style metric reported beside macro-F1 in Gate 1.

**`auto_label` band.** The Confidence router band for scores at or above the high threshold, where the fast tier's decision is acted on without the Policy reasoner.

**Bluesky.** The primary platform: read through the Jetstream firehose, acted on through a Skyware labeler, with labels that users subscribe to and can set to hide, warn or ignore ([Bluesky stackable moderation](https://bsky.social/about/blog/03-12-2024-stackable-moderation)).

**BNSP AUC.** Background-negative, subgroup-positive AUC: the AUC over background negatives plus a subgroup's positives, which falls when the model under-flags hate aimed at that subgroup ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561)).

**BPSN AUC.** Background-positive, subgroup-negative AUC: the AUC over background positives plus a subgroup's negatives, which falls when neutral mentions of that subgroup are over-flagged ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561)).

**Canonicaliser.** The Normalisation component that folds homoglyphs, reverses leetspeak and repairs spacing before any model sees text; one such canonicaliser cut an overall label-flip rate from 8.7% to 3.0% ([Baszta](https://arxiv.org/pdf/2609.29266)).

**cardiffnlp/twitter-roberta-base-hate-latest.** The tweet-pretrained RoBERTa fine-tuned on 13 English hate datasets, macro-F1 0.753 averaged over them, CC-BY-4.0, from which the fast tier is fine-tuned ([model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest)).

**Cascade.** The architecture in which a cheap encoder scores everything and an LLM re-judges only the uncertain band; an encoder plus an LLM on 43 to 62% of traffic recovered most of the LLM's F1 in GLiNER Guard ([GLiNER Guard](https://arxiv.org/html/2605.05277)).

**CGA-CMV (Conversations Gone Awry, ChangeMyView).** A ConvoKit corpus of Reddit conversations labelled by moderator removals, used as the Gate 5 proxy for the Harassment aggregator ([ConvoKit](https://convokit.cornell.edu/documentation/awry_cmv.html)).

**Civil Comments.** About 1.8 million CC0 news-site comments with float toxicity subtypes, whose Jigsaw Unintended Bias variant adds 24 identity columns ([civil_comments card](https://huggingface.co/datasets/google/civil_comments)); the source of the `toxic` head and the Gate 3 audit.

**claude-haiku-5-5.** The Anthropic model used on the live Policy reasoner path with the same policy prompt as the open configuration.

**Confidence router (Stage 4).** The stage that sorts fast-tier scores into `pass`, `escalate` and `auto_label` bands using thresholds set per target group during evaluation.

**Counter speech.** Content that argues against, mocks or refutes hate, even when it repeats hostile words; exception E1 in the policy, and the HateCheck functionality that BERT models and Perspective fail on 67 to 85% of cases ([HateCheck](https://aclanthology.org/2021.acl-long.4/)).

**Datasheet.** The structured documentation released with the own corpus covering motivation, composition, collection, preprocessing, annotation, uses, distribution, maintenance and limitations.

**Davidson 2017.** A 24,783-tweet dataset labelled hate, offensive or neither, only about 5% hate, sampled through a slur lexicon ([Davidson et al.](https://ar5iv.labs.arxiv.org/html/1703.04009)); a source of the `hate3` head.

**Detoxify `unbiased`.** The Apache-2.0 RoBERTa model trained on Jigsaw Unintended Bias, bias metric 93.74 ([Detoxify README](https://github.com/unitaryai/detoxify)); the harassment-subtype baseline.

**DID (decentralised identifier).** The stable account identifier in the AT Protocol, distinct from the changeable handle; the project pseudonymises DIDs with an HMAC.

**Discord bot.** The secondary deployment, built with discord.py, running in servers the team controls, where `timeout` or `delete` happen only above the strict threshold.

**DSA (EU Digital Services Act).** The regulation requiring per-decision statements of reasons (Article 17) and reporting of automated-system accuracy and error rates (Article 15) ([European Commission](https://digital-strategy.ec.europa.eu/en/policies/dsa-brings-transparency)); Article 40 governs researcher data access.

**DynaHate.** About 40,000 adversarially written entries across four rounds, 54% hateful, with type and target fields, CC BY 4.0 ([DynaHate repo](https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset)); training data and a temporal-slice source.

**EDA (easy data augmentation).** Cheap text perturbations such as synonym replacement and swaps that lifted DeBERTa-v3-large from 0.773 to 0.799 macro-F1 on Measuring Hate Speech ([target-aware augmentation](https://arxiv.org/html/2410.08053v1)); the first augmentation step.

**`escalate` band.** The Confidence router band between the low and high thresholds, whose items are sent to the Policy reasoner; the share of posts in it is the escalation rate reported in Gate 6.

**Fast tier (Stage 3).** The multi-head encoder that scores every post for `hate3`, `toxic`, `harass_type`, `target`, `severity` and `rationale`, exported to ONNX INT8 and served from a free CPU Space.

**gpt-5-nano.** The OpenAI model usable on the live Policy reasoner path, listed at $0.05 input and $0.40 output per million tokens ([OpenAI pricing](https://developers.openai.com/api/docs/pricing)).

**gpt-oss-safeguard-20b.** OpenAI's open-weights, Apache-2.0 policy-following model with 21B parameters and 3.6B active that classifies text against a policy supplied at inference time ([model card](https://huggingface.co/openai/gpt-oss-safeguard-20b)); the reproducible reasoner configuration.

**Guard model.** A safety classifier tuned for LLM prompt and response safety (Llama Guard, ShieldGemma, WildGuard); not used, because Llama Guard 4 has no harassment class and reports 61% English F1 ([Llama Guard 4 card](https://huggingface.co/meta-llama/Llama-Guard-4-12B)).

**Harassment aggregator (Stage 6).** The service that computes `pile_on` and `repeat_targeting` over (author, target) pairs and reply threads inside sliding time windows.

**`harass_type`.** The multi-label fast-tier head with values insult, threat, identity_attack and sexual_harassment.

**`hate3`.** The three-class fast-tier head with values hate, offensive and normal, in the HateXplain and Davidson style.

**HateBench.** A benchmark of LLM-generated hate on which the cardiffnlp model was the best detector at F1 0.864 and TextFooler attacks reached success rates of 0.966 to 0.975 ([HateBench](https://arxiv.org/html/2501.16750)).

**HateCheck.** A functional test suite of 3,728 cases across 29 functionalities and 7 protected groups, CC BY 4.0 ([HateCheck card](https://huggingface.co/datasets/Paul/hatecheck)); the Gate 2 test, never trained on.

**HateXplain.** 20,148 Twitter and Gab posts with three-class labels, target communities and token-level rationales, Krippendorff's alpha 0.46 ([HateXplain](https://ar5iv.labs.arxiv.org/html/2012.10289)); the primary source for `hate3`, `target` and `rationale`.

**Hinglish.** Hindi-English code-mixed text, a named stretch goal only, for which Multilingual HateCheck is reserved.

**Implicit hate.** Hostility expressed without slurs or profanity through stereotypes, irony, coded terms or incitement, which BERT detects at only 58.0 macro-F1 over six categories ([ElSherief et al.](https://aclanthology.org/2021.emnlp-main.29/)); policy clause H5.

**Implicit Hate Corpus.** The MIT-licensed tweet corpus with explicit, implicit and not-hate labels and six implicit categories, obtained after a short survey ([implicit-hate repo](https://github.com/SALT-NLP/implicit-hate)); the default held-out dataset for Gate 4.

**India IT Rules 2026 amendment.** The February 2026 amendment that cut takedown windows to 3, 36 and 2 hours depending on the trigger ([Chambers](https://chambers.com/articles/government-notifies-information-technology-amendment-rules-2026)); awareness only.

**Ingestion (Stage 1).** The Jetstream consumer and Discord listener that bring posts into the pipeline with their reply references.

**INT8 quantisation.** Converting model weights and activations to 8-bit integers for faster CPU inference through ONNX Runtime, giving INT8 BERT up to 2.9x gains ([Microsoft](https://opensource.microsoft.com/blog/2021/03/01/optimizing-bert-model-for-intel-cpu-cores-using-onnx-runtime-default-execution-provider/)).

**IoU-F1.** An explainability metric scoring overlap between predicted and human rationale spans; SRA reaches 0.539 against 0.120 to 0.141 for attention baselines ([SRA](https://arxiv.org/html/2511.07065)).

**Jetstream.** Bluesky's public JSON firehose, with no authentication for the live tail, collection and DID filters and cursor replay ([Jetstream docs](https://bsky.network/docs/jetstream/)).

**Jigsaw Unintended Bias.** The Kaggle competition variant of Civil Comments with 24 identity columns, scored with Subgroup, BPSN and BNSP AUCs ([jigsaw_unintended_bias card](https://huggingface.co/datasets/google/jigsaw_unintended_bias)).

**Krippendorff's alpha.** A chance-corrected agreement coefficient for any number of raters and label types; reference values are 0.46 for HateXplain and 0.45 for SBIC ([HateXplain](https://ar5iv.labs.arxiv.org/html/2012.10289); [SBIC card](https://huggingface.co/datasets/allenai/social_bias_frames)).

**Labeler.** A Bluesky service that publishes signed labels, each with a source DID, a subject URI, a value and an optional negation flag, which subscribers' clients interpret according to their settings ([AT Protocol label spec](https://atproto.com/specs/label)); the project runs one with Skyware.

**Macro-F1.** The unweighted mean of per-class F1 scores, which gives rare classes equal weight; the standard shared-task metric and the Gate 1 metric.

**Manifest.** The JSON file per dataset version recording source, revision, licence, checksums, row counts and head masks, tracked in git and tagged on every MLflow run.

**Measuring Hate Speech.** The UC Berkeley D-Lab corpus of 136k ordinal annotations combined by IRT into a continuous score, CC BY 4.0 ([card](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech)); the `severity` source.

**Model card.** The release document for a checkpoint listing training data, gate results, failure modes and upstream licences.

**Multilingual HateCheck.** The ten-language extension of HateCheck with 36,582 cases, CC BY 4.0 ([MHC repo](https://github.com/rewire-online/multilingual-hatecheck)); reserved for the Hinglish stretch goal.

**Normalisation (Stage 2).** Unicode and homoglyph folding, de-leeting, spacing repair, language identification and de-duplication, run before any model.

**OLID / OffensEval.** The offensive-language dataset and shared task whose level A labels are mirrored in `cardiffnlp/tweet_eval`; the best 2020 English system reached 0.920 macro-F1 ([OffensEval 2023](https://www.cambridge.org/core/journals/natural-language-engineering/article/offenseval-2023-offensive-language-identification-in-the-age-of-large-language-models/2605A4C9E45354D36C0B732B49DB8CA3)); Gate 1 asks for 0.80.

**omni-moderation.** OpenAI's free hosted moderation endpoint, used only as an evaluation reference signal, never in the pipeline ([OpenAI moderation guide](https://developers.openai.com/api/docs/guides/moderation)).

**ONNX.** An open model format whose runtime serves the fast tier on CPU after INT8 quantisation.

**Overturn rate.** The share of automated decisions reversed by reviewers or on appeal; a Gate 6 metric and the Article 15 error-rate proxy.

**p95 latency.** The 95th-percentile response time; Gate 6 reports median and p95 per 1,000 posts, and Phase 1 requires p95 under 50 ms on CPU.

**`pass` band.** The Confidence router band for scores below the low threshold, where no action is taken.

**Perspective API.** Jigsaw's free toxicity API, which ends service after 31 December 2026 ([perspectiveapi.com](https://perspectiveapi.com/)); not used.

**Phase and gate.** A phase is one of the six project periods from Phase 0 Harness and baselines to Phase 5 Hardening and write-up, each with an exit gate in the [Roadmap](10-roadmap.md); a gate is one of the six evaluation gates (In-domain, Functional, Fairness, Generalisation, Harassment, Systems) that a release must clear and report in one table.

**`pile_on`.** The Harassment aggregator signal raised when many distinct flagged authors reply to one target inside a time window; policy clause R5.

**Policy clause.** A numbered rule in the [Moderation policy](08-moderation-policy.md) (H, R, O, E or C series) that every decision cites.

**Policy reasoner (Stage 5).** The LLM that receives the policy as a cached prompt plus the post and its context and returns strict JSON with `violation`, `category`, `target`, `severity`, `policy_clause`, `rationale` and `confidence`.

**Power mean (p = -5).** The generalised mean used by the Jigsaw competition to combine per-subgroup AUCs so that the worst subgroups dominate ([bias_auc implementation](https://huggingface.co/spaces/Intel/bias_auc/blob/main/bias_auc.py)).

**PR-AUC.** Area under the precision-recall curve, which stays informative at very low prevalence; the Gate 5 metric beside positive-class F1.

**Prescriptive annotation.** Labelling against a written guideline rather than personal opinion ([Röttger et al. 2022](https://arxiv.org/pdf/2112.07475)); the stance of the [Annotation guidelines](09-annotation-guidelines.md).

**Pseudonymisation.** Replacing an identifier with a keyed hash so records can be linked without naming anyone; reversible only while the key exists.

**`rationale`.** The token-span fast-tier head trained on HateXplain rationales, and the one-sentence explanation field in the reasoner's JSON.

**Reclaimed slur.** An in-group use of a slur with no third-party hostility; policy exception E2 and a HateCheck functionality on which Perspective scored 28.4% ([HateCheck](https://aclanthology.org/2021.acl-long.4/)).

**`repeat_targeting`.** The Harassment aggregator signal raised when one author is flagged against the same target across multiple days; policy clause R6.

**Review queue.** The Next.js dashboard with keyboard triage, span highlights, cited clause, confidence, strength knob, allow-list, appeals and write-back.

**SAE (Standard American English).** The comparison variety for the AAE false-positive audit in Gate 3.

**SBIC (Social Bias Frames).** About 147k annotations with offensiveness, intent, target and implied-stereotype fields, CC BY 4.0, alpha 0.45 ([SBIC card](https://huggingface.co/datasets/allenai/social_bias_frames)).

**Section 230.** The US provision shielding platforms from liability for user content, still in force as of December 2026 with sunset bills in committee ([H.R. 6746](https://www.congress.gov/bill/119th-congress/house-bill/6746)).

**`severity`.** The ordinal fast-tier head with values 0 none, 1 low, 2 medium and 3 high, defined in policy D6.

**Skyware.** The TypeScript library whose `@skyware/labeler` runs a Bluesky labeler with only an account, a domain and SSL ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)).

**Soft label.** A probability distribution over classes that preserves annotator disagreement instead of a majority vote.

**Statement of reasons.** The per-decision explanation required by DSA Article 17, which one audit-log record can render.

**Strength knob.** The Low/High control in the review queue, after Reddit's filter where Low "filters the least content but with the most accurate results" ([The Register](https://www.theregister.com/2024/03/07/reddit_introduces_aipowered_harassment_filter/)).

**Subgroup AUC.** The AUC computed only on a subgroup's own positives and negatives ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561)); reported with BPSN and BNSP in Gate 3.

**TAKE IT DOWN Act.** The US law whose 48-hour removal duty for non-consensual intimate imagery took effect on 19 May 2026 ([FTC](https://www.ftc.gov/media/ftc-enforces-compliance-take-it-down-act)); outside the project's text-only scope.

**`target`.** The multi-label fast-tier head over race_ethnicity, religion, gender, sexual_orientation, disability, nationality_origin, caste, age, other and none, matching policy D4.

**Temporal slice.** A Gate 4 split that trains on older data and tests on newer data, built from the own corpus, DynaHate rounds and a neologism suite.

**`toxic`.** The binary fast-tier head in the Jigsaw sense of rudeness likely to make someone leave a discussion.

**ToxiGen.** 274,186 GPT-3-generated statements about 13 groups, 98.2% implicit ([ToxiGen](https://arxiv.org/abs/2203.09509)); gated behind an HF token with an unstated licence.

**tweet_eval.** The Hugging Face mirror of Twitter benchmarks including OLID offensive and HatEval hate with text included ([tweet_eval card](https://huggingface.co/datasets/cardiffnlp/tweet_eval)); used instead of rehydrating tweet IDs.

**UK Online Safety Act 2023.** The UK law whose illegal-content duties, covering hate and harassment, have applied since March 2025 ([Online Safety Act 2023](https://en.wikipedia.org/wiki/Online_Safety_Act_2023)); awareness only.

**`warn` and `hide`.** The two Bluesky label behaviours the project uses: `warn`, the default, shows a warning over the post but leaves it visible; `hide` removes it from view for subscribers who opt in.

**Write-back.** Recording reviewer and appeal decisions as corrected labels in the training store so the next model learns from them.
