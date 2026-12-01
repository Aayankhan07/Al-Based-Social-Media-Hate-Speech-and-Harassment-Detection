# Data plan

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This document says which datasets the project uses, how each one's labels map onto the six fast-tier heads, what is held out and why, how splits are made without leakage, how the team's own Bluesky thread corpus is collected and de-identified, how training data is augmented, and how every data artefact is versioned. It is written for whoever runs `scripts/` in Phase 0 and for the annotators and reviewers who will later add to the training store. The model that consumes this data is described in the [Model plan](06-model-plan.md); the gates it must pass are in the [Evaluation plan](07-evaluation-plan.md); the privacy rules it must obey are in [Ethics, privacy and compliance](11-ethics-privacy-compliance.md).

## 1. Dataset catalogue

Sizes, licences and access notes below are taken from the source linked in each row. "Partial" in the heads column means the dataset informs the head only through a partial label (see section 2).

| Dataset | Hugging Face id or URL | Size | Platform | Label scheme | Licence | Access status | Fast-tier heads |
|---|---|---|---|---|---|---|---|
| HateXplain ([card](https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain); [paper](https://ar5iv.labs.arxiv.org/html/2012.10289)) | `Hate-speech-CNERG/hatexplain` | 20,148 posts (9,055 Twitter, 11,093 Gab); 919 undecided | Twitter, Gab | hatespeech / offensive / normal; per-annotator targets (10 groups); token rationales | cc-by-4.0 tag vs MIT text, unresolved | Open; 8:1:1 split by post-ID file | `hate3`, `toxic`, `target`, `rationale`, `harass_type` |
| Davidson 2017 ([card](https://huggingface.co/datasets/tdavidson/hate_speech_offensive); [paper](https://ar5iv.labs.arxiv.org/html/1703.04009)) | `tdavidson/hate_speech_offensive` | 24,783 tweets; about 5% hate | Twitter | hate / offensive / neither with vote counts | "unknown" tag vs MIT text, unresolved | Open; single split; usernames not anonymised | `hate3`, `toxic`, `harass_type` |
| Measuring Hate Speech ([card](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech); [paper](https://arxiv.org/abs/2009.10277)) | `ucberkeley-dlab/measuring-hate-speech` | 136k annotations over about 50.1k comments | YouTube, Twitter, Reddit | ten ordinal items combined by IRT into a continuous score; target identities | CC BY 4.0 | Open | `severity`, `target`, `harass_type` (weak) |
| Civil Comments / Jigsaw Unintended Bias ([civil_comments](https://huggingface.co/datasets/google/civil_comments); [jigsaw_unintended_bias](https://huggingface.co/datasets/google/jigsaw_unintended_bias)) | `google/civil_comments`, `google/jigsaw_unintended_bias` | 1,804,874 / 97,320 / 97,320 | About 50 English news sites, 2015 to 2017 | float toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit; 24 identity columns | CC0 | Open | `toxic`, `harass_type`, `severity` (weak); identity columns for Gate 3 only |
| DynaHate ([GitHub](https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset); [paper](https://arxiv.org/abs/2012.15761)) | GitHub v0.2.3 | About 40,000 entries, four rounds, 54% hateful | Synthetic | hate / nothate; Type; Target | CC BY 4.0 | Open; train/dev/test | `hate3` (partial), `toxic` (partial), `target`, `severity`, `harass_type` |
| ToxiGen ([card](https://huggingface.co/datasets/toxigen/toxigen-data); [GitHub](https://github.com/microsoft/TOXIGEN); [paper](https://arxiv.org/abs/2203.09509)) | `toxigen/toxigen-data` | 274,186 statements; `annotated` 8.96k / 940 | GPT-3-generated | toxic / benign; 13 target groups; 98.2% implicit | Not stated anywhere (uncertain) | Gated: HF token; Microsoft form "optional for tracking" | `hate3` (partial), `toxic`, `target`, `harass_type` |
| Implicit Hate Corpus ([GitHub](https://github.com/SALT-NLP/implicit-hate); [paper](https://aclanthology.org/2021.emnlp-main.29/)) | GitHub, Dropbox zip | 22,584 tweets; 6,346 implicit with six categories | Twitter | explicit_hate / implicit_hate / not_hate; implicit category | MIT | Short survey, then download | `hate3` (partial), `toxic` (partial), `harass_type`; categories for evaluation only |
| Social Bias Frames ([card](https://huggingface.co/datasets/allenai/social_bias_frames)) | `allenai/social_bias_frames` | 112,900 / 16,738 / 17,501 annotation rows | Reddit, Twitter, Gab, Stormfront | offensiveYN, intentYN, sexYN, whoTarget, targetMinority, targetCategory, targetStereotype | CC BY 4.0 | Open; viewer disabled | `hate3` (rule-mapped), `toxic`, `target`, `harass_type` |
| tweet_eval offensive ([card](https://huggingface.co/datasets/cardiffnlp/tweet_eval)) | `cardiffnlp/tweet_eval`, config `offensive` | 11,916 / 1,324 / 860 | Twitter | OLID level A: OFF / NOT | "Undefined"; Twitter ToS compliance required | Open, text included | `toxic`; Gate 1 OLID-style test set |
| tweet_eval hate ([card](https://huggingface.co/datasets/cardiffnlp/tweet_eval)) | `cardiffnlp/tweet_eval`, config `hate` | 9,000 / 1,000 / 2,970 | Twitter | HatEval: hate / not, targets limited to women and immigrants | "Need permission" via the HatEval site | Open, text included | Evaluation only (restricted target definition) |
| HateCheck ([card](https://huggingface.co/datasets/Paul/hatecheck); [paper](https://aclanthology.org/2021.acl-long.4/)) | `Paul/hatecheck` | 3,728 cases, 29 functionalities, 7 protected groups | Synthetic templates | hateful / non-hateful with functionality, target_ident, direction | CC BY 4.0 | Open | None. Gate 2 test only; never trained on |
| Multilingual HateCheck ([GitHub](https://github.com/rewire-online/multilingual-hatecheck); [paper](https://ar5iv.labs.arxiv.org/html/2206.09917)) | GitHub CSVs | 36,582 cases, 10 languages incl. Hindi | Synthetic templates | as HateCheck, 34 functionalities | CC BY 4.0 | Open | None. Reserved for the Hinglish stretch goal |
| ConvoKit Conversations Gone Awry, CMV ([docs](https://convokit.cornell.edu/documentation/awry_cmv.html)) | ConvoKit download | 6,842 conversations, 42,964 comments | Reddit r/ChangeMyView | derailment labelled by moderator removals under Rule 2 | ConvoKit distribution | Open | None at post level. Gate 5 proxy for the Harassment aggregator |
| Qian et al. Reddit and Gab ([GitHub](https://github.com/jing-qian/A-Benchmark-Dataset-for-Learning-to-Intervene-in-Online-Hate-Speech); [counts](https://arxiv.org/pdf/2411.19017)) | GitHub `reddit.csv`, `gab.csv` | Reddit about 5,020 conversations / 22,324 comments; Gab 11,825 conversations / 33,776 posts | Reddit, Gab | hate indices per conversation segment; counter-responses | CC BY-NC 4.0 | Open download; Reddit metadata would need the Reddit API, which is not used | `hate3` (partial) at post level; thread-level baselines |
| Own Bluesky thread corpus (section 5) | Collected by the team | Target 1,000 to 2,000 threads | Bluesky | All six heads with soft labels; thread-level `pile_on`, `repeat_targeting` | Released de-identified under CC BY 4.0 after ethics review | Self-collected | All heads; Gate 5 primary |

Not used: Waseem & Hovy, Founta and the original HatEval and OLID distributions, which ship as tweet IDs that would cost $0.005 per post to rehydrate on X with no free lookups ([X pricing](https://docs.x.com/x-api/getting-started/pricing); [Waseem repo](https://github.com/zeeraktalat/hatespeech); [Founta repo](https://github.com/ENCASEH2020/hatespeech-twitter)), replaced by the `cardiffnlp/tweet_eval` mirrors; MetaHate, which is gated and binarised over 36 sets so the hate-versus-offensive distinction is lost ([HF card](https://huggingface.co/datasets/irlab-udc/metahate)); HateDay, gated and IDs-only ([HF card](https://huggingface.co/datasets/manueltonneau/hateday)); Hateful Memes, a v1 non-goal whose licence terms the notes could not verify ([HF mirror](https://huggingface.co/datasets/neuralcatcher/hateful_memes)); the Reddit Data API, which closes in March 2027 ([TechCrunch](https://techcrunch.com/2026/09/30/reddit-is-killing-rss-feeds-ending-public-api-access-because-of-ai-bots/)); Telegram, whose bot terms prohibit collection for machine learning ([Telegram ToS](https://telegram.org/tos/bot-developers?setln=en)); and Perspective API, which ends after 31 December 2026 ([perspectiveapi.com](https://perspectiveapi.com/)).

## 2. Head-mapping rules

Every training example carries a `head_mask` with one bit per head, and the loss for a head is computed only where the bit is set. When a dataset cannot inform a head, the bit is cleared and no label is imputed: mask, never fill, because the datasets define "effectively different tasks" ([Yin & Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886)). A **partial label** for `hate3` means the dataset says hate versus not-hate but not offensive versus normal; it is a loss on the hate probability alone, so the model is never told that a DynaHate "nothate" entry is "normal".

### 2.1 `hate3` (hate / offensive / normal)

| Dataset | Rule |
|---|---|
| HateXplain | Direct: hatespeech to hate, offensive to offensive, normal to normal. The 919 undecided posts keep their per-annotator distribution as a soft label and are excluded from hard-label metrics. |
| Davidson | Direct from the majority label; per-tweet vote counts become the soft label. |
| DynaHate | hate to hate; nothate to partial not-hate. |
| ToxiGen | toxic to hate (94.5% of toxic statements were labelled hate by human annotators, [ToxiGen PDF](https://arxiv.org/pdf/2203.09509)); benign to partial not-hate. The `annotated` config trains at sample weight 1.0; the generated `train` config at 0.3 (Phase 0 default, tuned in Phase 1). |
| Implicit Hate Corpus | implicit_hate and explicit_hate to hate; not_hate to partial not-hate. The six implicit categories are used only for category-aware evaluation, because incitement and white grievance are the categories most often missed ([ElSherief et al.](https://aclanthology.org/2021.emnlp-main.29/)). |
| SBIC | offensiveYN at or above 0.5 with whoTarget = group and a targetMinority to hate; offensiveYN at or above 0.5 with an individual or no group target to offensive; offensiveYN = 0 to normal; offensiveYN = 0.5 is kept as a 0.5 soft label. |
| tweet_eval offensive | NOT to normal; OFF to partial {hate, offensive}. |
| tweet_eval hate | Not used for training: HatEval counts only hate against women and immigrants, so its "not hate" may be hateful toward other groups. |
| Qian Reddit and Gab | The indexed hate posts to hate; other posts in the segment to partial not-hate. |
| Measuring Hate Speech, Civil Comments | Masked for `hate3` in v1. |

### 2.2 `toxic` (binary, Jigsaw sense)

Civil Comments toxicity at or above 0.5 is 1, otherwise 0, with the float kept as the soft label (the competition convention on the [card](https://huggingface.co/datasets/google/jigsaw_unintended_bias)). tweet_eval OFF is 1 and NOT is 0. HateXplain and Davidson hate or offensive is 1 and normal is 0, a project rule recorded in the [Decision log](15-decision-log.md), since both classes are rudeness likely to drive people out of a discussion. ToxiGen toxic is 1 and benign is 0. DynaHate hate and Implicit Hate hate are 1; their negatives are masked because perturbations and extremist-account tweets may be rude without being hateful. SBIC offensiveYN maps as a soft label. Measuring Hate Speech is masked.

### 2.3 `harass_type` (multi-label: insult, threat, identity_attack, sexual_harassment)

| Dataset | insult | threat | identity_attack | sexual_harassment |
|---|---|---|---|---|
| Civil Comments | insult at or above 0.5 | threat at or above 0.5 | identity_attack at or above 0.5 | masked; `sexual_explicit` is explicitness, not harassment |
| HateXplain | masked | masked | 1 for hatespeech with a target; 0 for normal | masked |
| Davidson | masked | masked | 1 for hate; 0 for neither | masked |
| DynaHate | masked | 1 for Type = Threatening | 1 for hate | masked |
| ToxiGen | 0 for benign | masked | 1 for toxic; 0 for benign | masked |
| Implicit Hate Corpus | masked | 1 for category threatening | 1 for implicit or explicit hate | masked |
| SBIC | 1 for offensive with an individual target | masked | masked | masked; `sexYN` is lewdness, not harassment |
| Measuring Hate Speech | 1 when the `insult` item is 3 or 4, at sample weight 0.5 | masked | masked | masked |
| Own corpus and reviewer write-back | direct | direct | direct | direct |

`sexual_harassment` has no public training source in this catalogue. It is supplied by the own corpus, by reviewer write-back and by targeted augmentation (section 6), and the model card will say so.

### 2.4 `target` (multi-label over the ten project values)

Source target labels map as follows: race_ethnicity from HateXplain African, Caucasian, Hispanic and Asian, ToxiGen Asian, Chinese, Black, Latino and Native American, and the race categories of SBIC, DynaHate and Measuring Hate Speech; religion from HateXplain Islam and Jewish, ToxiGen Muslim and Jewish, and the religion categories elsewhere; gender from HateXplain and ToxiGen Women plus ToxiGen LGBTQ (which also maps to sexual_orientation because the group spans both); sexual_orientation from HateXplain Gay and ToxiGen LGBTQ; disability from ToxiGen mental and physical disability; nationality_origin from HateXplain Refugee and Arab, ToxiGen Middle Eastern and Mexican (also race_ethnicity) and DynaHate immigrant targets; age from SBIC and Measuring Hate Speech where present; other for any source target outside these; none for normal and not-hate examples. Caste has no public source in the catalogue and comes only from the own corpus and the Hinglish stretch goal. A post with hate but no recorded target has `target` masked, not set to `none`. Civil Comments identity columns mark mention, not targeting, so they never train this head; they feed Gate 3 only ([Borkan et al.](https://ar5iv.labs.arxiv.org/html/1903.04561)).

### 2.5 `severity` (0 none, 1 low, 2 medium, 3 high)

Measuring Hate Speech is the primary source: its continuous IRT score is bucketed by quantile as a Phase 0 default (bottom 50% to 0, 50 to 75% to 1, 75 to 90% to 2, top 10% to 3), with the cut points fixed after 50 spot-checked examples per bucket against D6 of the [Moderation policy](08-moderation-policy.md) and recorded in the Decision log. DynaHate Type maps Animosity to 1, Derogation to 2, Support for Hateful Entities to 2, Dehumanization to 3 and Threatening to 3, and nothate to 0. Civil Comments severe_toxicity at or above 0.5, or toxicity and threat both at or above 0.5, maps to 3; toxicity below 0.5 maps to 0; other toxic comments are masked. HateXplain, Davidson, ToxiGen, Implicit Hate and SBIC contribute 0 for their negative class and are masked for positives. The own corpus is labelled directly. Continuous severity regression is not attempted, because the one intensity-regression benchmark found scored only 29.42% ([TRAC 2024](https://aclanthology.org/2024.trac-1.17.pdf)).

### 2.6 `rationale` (token spans)

HateXplain token rationales, taken as the tokens marked by a majority of annotators, are the only public source; the loss is computed only on posts labelled hate or offensive. All other datasets are masked. The own corpus adds spans marked by annotators under the [Annotation guidelines](09-annotation-guidelines.md).

## 3. Held-out rules

- **HateCheck is never trained on.** No HateCheck case, template or paraphrase enters training or augmentation, and HateCheck never sets router thresholds. Every training manifest is checked for near-duplicates against HateCheck after Normalisation (Jaccard at or above 0.7 on character 5-grams) and hits are removed and logged. Because DynaHate transfers unusually well to HateCheck, 0.845 for DistilBERT ([To Jev or Not](https://arxiv.org/html/2610.03324)), Gate 2 is reported with and without DynaHate in training. Multilingual HateCheck is held out the same way for the Hinglish stretch goal.
- **One full dataset is held out per cross-dataset run.** The default Gate 4 run holds out the Implicit Hate Corpus; a second holds out DynaHate. Each reports held-out macro-F1 beside in-domain macro-F1 and states the drop, which the literature puts at 10 to 30 points ([Yin & Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886)).
- **Temporal slices.** (a) Own corpus: train on the first 60% of collection days, a 7-day gap, test on the last 40%. (b) DynaHate: train on rounds 1 and 2, test on rounds 3 and 4, since rounds were created in sequence against successive models ([DynaHate paper](https://arxiv.org/abs/2012.15761)). (c) A Hatevolution-style neologism suite, re-scored weekly for label flips ([Hatevolution](https://arxiv.org/html/2506.12148)).
- **CGA-CMV** never trains the fast tier; it evaluates the Harassment aggregator only.

## 4. Splits and leakage checks

Published splits are respected where they exist (HateXplain's post-ID file, SBIC, Civil Comments, ToxiGen `annotated`, DynaHate, tweet_eval); Davidson is split 80/10/10 stratified by label with seed 20261201. Validation serves early stopping and router thresholds; test is touched once per release.

- **Author overlap.** About 65% of Waseem's hate speech came from two users present in both train and test ([Yin & Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886)). @-mentions are stripped in Normalisation, and the own corpus is group-split by author pseudonym and thread root so no author or thread appears in two splits.
- **Near-duplicate removal.** After Normalisation, exact duplicates are dropped and MinHash on character 5-grams at Jaccard 0.8 or above drops the later copy; a near-duplicate across train and any evaluation split is dropped from train. De-duplication runs across datasets too, because SBIC draws on Davidson, Founta and Waseem tweets. Counts removed go into the manifest.
- **Sampling bias is recorded, not fixed.** Davidson sampled only lexicon-matching tweets and Founta used 12.5% boosted sampling ([Davidson et al.](https://ar5iv.labs.arxiv.org/html/1703.04009); [Founta et al.](https://ar5iv.labs.arxiv.org/html/1802.00393)); the manifest states each dataset's sampling frame.

## 5. Own Bluesky thread corpus

### 5.1 Jetstream consumer filters

The consumer in `src/ingest/` connects to a public Jetstream endpoint (`wss://jetstream.us-west.bsky.network` or `us-east`), which needs no authentication for the live tail, with `wantedCollections=app.bsky.feed.post`, commit events only, and `?cursor=N` replay on reconnect; delivery is at-least-once, so events are de-duplicated on the `at://` URI ([Jetstream docs](https://bsky.network/docs/jetstream/)). It checkpoints the cursor every 10 seconds and tolerates gaps, since the replay window is undocumented. Kept fields: `uri`, `cid`, author DID, `createdAt`, `text`, `langs`, `reply.parent.uri`, `reply.root.uri`, mention facets and an embed flag; no media is downloaded; posts without text or without English (tag plus language identification) are dropped. A posts-only zstd stream is about 850 MB per day ([jazco.dev](https://jazco.dev/2024/09/24/jetstream/)), so the raw buffer is a rolling 30 days and only sampled threads are kept beyond that. Delete commits remove posts from the working corpus within 7 days.

### 5.2 Thread reconstruction

Posts are grouped by `reply.root.uri`, and `reply.parent.uri` gives the tree. A thread is complete if its root was observed in-stream, otherwise partial and flagged; the consumer runs continuously from the start of Phase 3 so most roots are captured. The target of a reply is the author of its parent post, with mentioned accounts as secondary targets. Threads need at least 3 replies and are capped at 50, deepest branches truncated first and flagged.

### 5.3 Sampling to 1,000 to 2,000 threads

Harassment is rare, 0.5% of messages in the one real DM corpus with labels ([DM study](https://arxiv.org/html/2512.14700)), so a uniform sample would contain too few positives. Following the recommendation to start from a random sample and then boost ([Yin & Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886)), three strata are drawn and the stratum is recorded on every thread so prevalence can be re-weighted:

- **Stratum A, random (40%)**: threads with at least 5 replies and 3 distinct repliers, sampled uniformly per day. This gives the base-rate estimate.
- **Stratum B, score-boosted (40%)**: threads in which at least one reply fell in the `escalate` or `auto_label` band of the Phase 1 fast tier.
- **Stratum C, structure-boosted (20%)**: threads in which one account received replies from at least 5 distinct authors within 24 hours, or in which one author replied to the same target on at least 3 distinct days in 30 days. These are the candidate `pile_on` and `repeat_targeting` cases.

Planning targets: at least 1,000 threads, 2,000 preferred; at least 500 reply-level positives on `toxic`; at least 150 threads with a confirmed thread-level label. Raw and re-weighted prevalence are both reported.

### 5.4 De-identification

Author DIDs become HMAC-SHA256 pseudonyms under a secret held by two custodians outside the repository; handles, display names and avatars are dropped; @-mentions become `@user_<short pseudonym>`, URLs `[url]`, e-mail addresses and phone numbers `[contact]`. Timestamps are kept to the minute in the working corpus for the aggregator and rounded to the hour in any released copy. No follower graph, geolocation or media is stored. Because direct quotations can re-identify users, the released corpus excludes posts deleted before release and the datasheet warns against text search ([PETLP](https://arxiv.org/html/2508.09232v1); [DLT-Corpus](https://arxiv.org/pdf/2602.22045)). The key is destroyed on the date set in [Ethics, privacy and compliance](11-ethics-privacy-compliance.md).

### 5.5 Storage format and retention

Raw stream buffer `data/raw/bluesky/YYYY-MM-DD.jsonl.zst` (git-ignored, 30-day rolling); de-identified threads `data/interim/threads.parquet`; annotated corpus `data/processed/own_corpus_v<N>.parquet` with per-annotator soft labels; manifests with checksums in `data/manifests/`, tracked in git. The working corpus is retained until the end of November 2027, six months after Phase 5, unless the ethics review extends it; the released corpus persists under its licence.

## 6. Augmentation plan

Augmentation is applied after splitting, to the training split only, and every augmented row carries an `aug_method` field so it is never counted in dataset-size claims or leaked into validation.

1. **EDA first.** Easy data augmentation alone lifted DeBERTa-v3-large on Measuring Hate Speech from 0.773 to 0.799 macro-F1 and religion-target hate-F1 from 0.485 to 0.628, and "generally outperformed generation-only augmentation" ([target-aware augmentation](https://arxiv.org/html/2410.08053v1)). EDA runs on positives for under-represented `target` values until each reaches the median count.
2. **Targeted LLM paraphrase second.** T5 plus EDA reached 0.805 macro-F1 in the same study; unfiltered LLM augmentation adds about 4 to 6% F1 in low-resource settings ([Springer Computing 2025](https://link.springer.com/article/10.1007/s00607-025-01518-8)), but a 2024 review calls the evidence for subjective tasks "mixed" ([LLM synthetic data review](https://arxiv.org/pdf/2411.15175v4)). LLM-generated items are capped at 20% of positives per target, a 10% sample is human-verified, and each batch passes a BPSN-style dialect audit, because GPT-4 labels raised the Black-aligned hate rate to 2.7x against 2.2x for human labels ([Okpala & Cheng](https://par.nsf.gov/servlets/purl/10612700)) and LLM labels over-predicted the hostile class, 243 false positives against 124 ([TikTok active-learning study](https://arxiv.org/html/2604.13899v1)).
3. **Obfuscated copies third.** Ten per cent of training positives receive one of homoglyph substitution, leetspeak, inserted or removed spaces. Adversarial training restored typo, leetspeak and insertion performance "close to baseline" but not whitespace removal ([Gröndahl et al.](https://ar5iv.labs.arxiv.org/html/1808.09115)), so the model sees both raw and canonicalised forms. A held-out attack set uses perturbation types not used in augmentation, since robustness measured on attacks that were also augmentations is optimistic ([Baszta](https://arxiv.org/pdf/2609.29266)).
4. **DynaHate adversarial rounds** are already in the catalogue, about 40,000 entries over four rounds with about 15,000 perturbations ([DynaHate paper](https://arxiv.org/abs/2012.15761)); rounds 3 and 4 leave training when they serve as the temporal test slice.

## 7. Data versioning with manifests and checksums

Every dataset version has a manifest `data/manifests/<name>@<version>.json` with: source URL and Hugging Face revision or Git commit, download date, licence string and the uncertainty note from section 9, SHA-256 of every file, row counts per split, class counts, `head_mask` per head, the preprocessing version, near-duplicate and HateCheck-overlap counts removed, and for the own corpus the sampling strata and annotation version (v0 raw, v1 annotated, v2 adjudicated, v3 release). `scripts/download_datasets.py` writes manifests and `scripts/verify_manifests.py` re-hashes files in CI. Every MLflow run is tagged with the manifest identifiers, the policy version and the code commit, so any reported number can be traced to exact bytes.

## 8. Datasheet outline for the released corpus

The datasheet follows the standard sections and states annotator attitudes only in aggregate, as annotator-attitude research recommends ([Sap et al. 2022](https://aclanthology.org/2022.naacl-main.431); [Arabic NLP lessons](https://arxiv.org/pdf/2605.20786)): motivation (why a Bluesky thread corpus, who built it); composition (threads and replies per stratum, raw and re-weighted prevalence per head, `pile_on` and `repeat_targeting` counts, date range); collection (Jetstream filters, strata, inclusion rules, deletion handling); preprocessing and de-identification; annotation (guideline version, three-annotator minimum, soft labels, Krippendorff's alpha per head, aggregate attitude and demographic summaries, wellbeing protocol); uses and non-uses (moderation research only; no re-identification or profiling); distribution (licence, access, version, checksum); maintenance (contact, deletion requests, re-annotation plans); and known limitations (English-only, Bluesky-only, boosted strata, label subjectivity).

## 9. Licence and access uncertainties

ToxiGen states no licence on its card or README and needs an HF token, with the Microsoft form described as optional ([card](https://huggingface.co/datasets/toxigen/toxigen-data); [GitHub](https://github.com/microsoft/TOXIGEN)); its approval latency is not in the notes, so the Phase 0 script treats it as optional and the model is trained with and without it if approval lags. Hateful Memes' LICENSE.txt terms could not be verified and the challenge site could not be reached ([HF mirror](https://huggingface.co/datasets/neuralcatcher/hateful_memes)); it is a non-goal in any case. HateXplain's and Davidson's cards disagree with their own metadata (cc-by-4.0 versus MIT; "unknown" versus MIT), so both are cited under both licences in the model card. tweet_eval `offensive` is "Undefined" and `hate` is "Need permission" with Twitter ToS compliance required, so that text is never redistributed ([card](https://huggingface.co/datasets/cardiffnlp/tweet_eval)). Qian et al. is CC BY-NC 4.0, so anything derived from it is non-commercial.
