# Literature review

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This review collects the published evidence behind the design decisions in the [Project charter](01-project-charter.md) and the [Architecture](04-architecture.md), so that the team can cite it in the final report without re-reading the research notes. It is organised by question rather than by paper: what the labels mean, what each model family achieves, what fails, how production systems are built, and what regulators require as of 1 December 2026. Every number links to its source. Dataset-level detail lives in the [Data plan](05-data-plan.md); gate definitions live in the [Evaluation plan](07-evaluation-plan.md); the clauses the system enforces are in the [Moderation policy](08-moderation-policy.md).

## 1. Problem definitions and label agreement

The terms in the project title are not interchangeable, and the datasets that define them disagree enough that Yin and Zubiaga call them "effectively different tasks" ([Yin & Zubiaga 2021](https://ar5iv.labs.arxiv.org/html/2102.08886)).

- **Hate speech** is an attack on a person or group because of a protected characteristic. Davidson et al. separate it from "offensive but not hate"; in their 24,783 tweets only 5% were majority-labelled hate, intercoder agreement was 92%, and hate-class precision of their best model was 0.44 ([Davidson et al. 2017](https://ar5iv.labs.arxiv.org/html/1703.04009)). HatEval restricts hate to women and immigrants ([HatEval system paper](https://ar5iv.labs.arxiv.org/html/2011.13238)).
- **Offensive or abusive** covers any insulting or profane content, including attacks on individuals; OLID layers it as offensive-or-not, targeted-or-untargeted, and individual, group or other target ([OffensEval 2019](https://ar5iv.labs.arxiv.org/html/1903.08983)). Founta et al. dropped "cyberbullying" because annotators could not apply it ([Founta et al. 2018](https://ar5iv.labs.arxiv.org/html/1802.00393)).
- **Toxic** (Jigsaw) means rudeness likely to make someone leave a discussion; Civil Comments stores toxicity and the subtypes severe_toxicity, obscene, threat, insult, identity_attack and sexual_explicit as rater fractions binarised at 0.5 ([civil_comments card](https://huggingface.co/datasets/google/civil_comments)).
- **Harassment** in Golbeck's 35,000-tweet corpus is a graded codebook in which only the worst content counts, giving about 15% positives ([Golbeck et al. 2017](https://www.springerprofessional.de/doi/10.1145/3091478.3091509)).
- **Cyberbullying** is defined by repetition and power imbalance, so the annotation unit is the session, a post plus its comments; the standard Instagram set has 2,218 labelled sessions and Vine 983, restricted to sessions with at least 15 comments ([Yi & Zubiaga 2023](https://www.arxiv.org/abs/2207.10639); [Hosseinmardi et al. 2015](https://ar5iv.labs.arxiv.org/html/1508.06257)).
- **Severity** is treated by Measuring Hate Speech as ten ordinal items combined by IRT into one continuous score from genocidal to supportive speech ([Kennedy et al. 2020](https://arxiv.org/abs/2009.10277)).

Agreement is low wherever the question is subjective. HateXplain reports Krippendorff's alpha of 0.46 with 919 posts on which all three annotators disagreed ([HateXplain](https://ar5iv.labs.arxiv.org/html/2012.10289)); SBIC reports alpha 0.45 and 82.4% pairwise agreement from a pool that was 82% White ([SBIC card](https://huggingface.co/datasets/allenai/social_bias_frames)); the Implicit Hate Corpus reports expert Fleiss kappa 0.61 ([ElSherief et al. 2021, ar5iv](https://ar5iv.labs.arxiv.org/html/2109.05322)); US and Indian annotators agreed on 67% of the same content ([multilingual survey 2026](https://arxiv.org/pdf/2603.19279)); and only about two-thirds of datasets report agreement at all ([Yin & Zubiaga 2021](https://ar5iv.labs.arxiv.org/html/2102.08886)). This is why the project trains `hate3`, `toxic`, `harass_type` and `severity` as separate heads mapped from the datasets that define them, and keeps soft labels in its own corpus.

## 2. Model families and reported numbers

### 2.1 Fine-tuned encoders

`cardiffnlp/twitter-roberta-base-hate-latest`, fine-tuned on 13 English hate datasets under CC-BY-4.0, reports macro-F1 0.753 averaged over them, 0.925 on Davidson, 0.845 on binary HateXplain and 0.565 on HatEval ([model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest)). On 3-class HateXplain the standard table is BERT 0.674 macro-F1 and 0.843 AUROC, BERT-HateXplain 0.687 and 0.851, and BERT-MRP 0.699 and 0.862, the best published classifier ([SRA reproduction](https://arxiv.org/html/2511.07065); [BERT-MRP](https://arxiv.org/abs/2211.00243)); the 2026 HIPPO paper's literature-best column still lists 69.9 ([HIPPO](https://arxiv.org/html/2608.25605)). On OLID-style data the best OffensEval 2019 system scored 0.829 and RoBERTa-large reached 0.920 in 2020 ([OffensEval 2023 re-evaluation](https://www.cambridge.org/core/journals/natural-language-engineering/article/offenseval-2023-offensive-language-identification-in-the-age-of-large-language-models/2605A4C9E45354D36C0B732B49DB8CA3)). Detoxify, Apache-2.0, reports mean AUC 98.64 on Jigsaw Toxic Comment and 93.74 on Unintended Bias ([Detoxify README](https://github.com/unitaryai/detoxify)).

The weakness is transfer. DistilBERT scores 0.80 to 0.82 in-domain but, trained on Measuring Hate Speech, 0.429 on DynaHate and 0.273 on HateCheck ([To Jev or Not](https://arxiv.org/html/2610.03324)); earlier surveys found BERT dropping 2 to 30 points across Twitter datasets and LSTM and CNN models losing more than 30 ([Yin & Zubiaga 2021](https://ar5iv.labs.arxiv.org/html/2102.08886)). Training on a union of many datasets is the most reliable remedy: cardiffnlp's 13-dataset recipe, and HIPPO's 36-dataset QLoRA fine-tune of Qwen3-4B, which averages 70.3 macro-F1 over 17 test tasks against 68.5 for the best per-task systems, trained in about one day on one H100 ([HIPPO](https://arxiv.org/html/2608.25605)).

### 2.2 LLMs, zero-shot and fine-tuned

In-domain, zero-shot frontier LLMs trail fine-tuned models. On a 48,049-tweet corpus, LoRA-tuned Phi-4 reached 91.84% accuracy, Llama-3.2-1B 91.53% and fine-tuned BERT-base 91.16%, while zero-shot DeepSeek-chat, o3 and Claude Sonnet 4 reached 82.45%, 82.37% and 79.79%; labelling the set with the three APIs cost $199.69 ([JVLC 2025](https://ksiresearch.org/jvlc/journal/JVLC2025N3/JVLC081.pdf)). In Reddit moderation, LoRA-tuned 4-bit Mistral-NeMo scored 0.779 accuracy against 0.658 for zero-shot GPT-4o, whose accuracy also declined between two API releases ([Reddit SLM study](https://arxiv.org/html/2410.13155v2)). HIPPO's zero-shot GPT-5-mini averaged 55.3 against the 70.3 of the fine-tuned 4B model ([HIPPO](https://arxiv.org/html/2608.25605)).

Cost and latency separate the families more than accuracy does: fine-tuned DistilBERT at 100 ms and $5 per million messages versus GPT-4 at about 1.1 s and $1,400 per million, a 260x gap ([GOSU.ai study](https://arxiv.org/abs/2510.17924)). LLMs win off-distribution: under temporal drift GPT-4o fell from 0.762 to 0.603 hateful-label macro-F1 while a RoBERTa fine-tuned on DynaHate rounds fell from 0.506 to 0.365 ([Hatevolution](https://arxiv.org/html/2506.12148)). Prompt design dominates: chain-of-thought lifted ChatGPT's HateXplain F1 from 0.82 to 0.87, while ten-shot prompting made it worse ([ChatGPT study](https://arxiv.org/html/2401.03346v1)).

### 2.3 Guard models and commercial APIs

Llama Guard 4 reports 61% F1 on English text averaged over its hazard categories, has no harassment category and is no better than Llama Guard 3 on text ([Llama Guard 4 card](https://huggingface.co/meta-llama/Llama-Guard-4-12B)). The policy-following alternative, `openai/gpt-oss-safeguard-20b` (21B parameters, 3.6B active, Apache-2.0, fits a 16 GB GPU), classifies against a policy supplied at inference time ([model card](https://huggingface.co/openai/gpt-oss-safeguard-20b)), and OpenAI concedes that "classifiers trained on tens of thousands of high-quality labeled samples can still outperform gpt-oss-safeguard" ([OpenAI announcement](https://openai.com/index/introducing-gpt-oss-safeguard/)). Among hosted APIs, the free `omni-moderation-latest` scores F1 0.996 on HateCheck when restricted to hate categories and 0.968 on newly added identities, where Perspective's hate-only configuration collapses to 0.143 ([Contextual Policy Engine](https://arxiv.org/html/2508.06204v1)); Perspective ends service after 31 December 2026 ([perspectiveapi.com](https://perspectiveapi.com/)). On LLM-written hate the cardiffnlp encoder was the best detector at F1 0.864, ahead of OpenAI Moderation at 0.852 ([HateBench](https://arxiv.org/html/2501.16750)).

## 3. Explainability and rationale methods

HateXplain established that models "that perform very well on classification do not score highly on explainability metrics", and that rationale supervision reduces target-community bias, raising GMB-Subgroup AUC from 0.762 to 0.807 ([HateXplain](https://ar5iv.labs.arxiv.org/html/2012.10289)). Rationale-supervised encoders keep classification near 0.68 to 0.70 macro-F1; SRA raises rationale plausibility to IoU-F1 0.539 against 0.120 to 0.141 for attention baselines ([SRA](https://arxiv.org/html/2511.07065)). Policy-grounded retrieval gives the most auditable explanation: the Contextual Policy Engine reaches HateCheck F1 0.988 with a cited policy chunk, and exempting a group from the policy correctly flipped 97.2 to 99.1% of its content without retraining ([Contextual Policy Engine](https://arxiv.org/html/2508.06204v1)); Meta's Class-RAG reports policy changes taking "minutes to hours" rather than "days to weeks" ([Class-RAG](https://arxiv.org/html/2410.14881v2)).

The human-factors evidence favours structured over fluent explanations. For 25 professional Snapchat moderators, structured span-level explanations (target plus protected attribute) cut decision time by 7.4% and were preferred by 84%, while generic policy-rule explanations had no effect ([Calabrese et al. 2024](https://arxiv.org/html/2406.04106)). Flawed GPT-3 explanations misled non-expert evaluators on roughly 20% of tweets ([Wang et al. 2023](https://arxiv.org/pdf/2305.17680)); only 60% of model explanations were accurate on hard toxic cases in BIASX ([Zhang et al. 2023](https://aclanthology.org/2023.emnlp-main.300.pdf)); and a 743-participant 2026 study found that explanation fluency shifted reliance rather than accuracy ([processing fluency study](https://dl.acm.org/doi/full/10.1145/3834580.3838739)). Target identification is tractable, with OffensEval subtask C at 0.660 and HIPPO at 70.3 on OffensEval20-C ([OffensEval 2023 re-evaluation](https://www.cambridge.org/core/journals/natural-language-engineering/article/offenseval-2023-offensive-language-identification-in-the-age-of-large-language-models/2605A4C9E45354D36C0B732B49DB8CA3); [HIPPO](https://arxiv.org/html/2608.25605)), but continuous severity is not: the one intensity-regression benchmark found scored 29.42% ([TRAC 2024 Amharic](https://aclanthology.org/2024.trac-1.17.pdf)), which is why this project uses four ordinal buckets.

## 4. Harassment and cyberbullying at thread, session and user level

Session-level work is data-starved and hard. A Llama-4-Scout pipeline given the preceding 50 messages on donated adolescent DMs reached positive-class F1 0.28 at 0.5% prevalence, and its second-stage re-check cut false positives from 156 to 109 at unchanged recall ([DM harassment study](https://arxiv.org/html/2512.14700)). Thread structure matters: a GNN over thread graphs "outperform[s] both context-agnostic baselines and linear context-aware methods" ([Graphically Speaking](https://arxiv.org/abs/2504.01902v1)). At user level, fusing per-post DistilBERT predictions with follower graphs lifted hateful-user F1 from 0.633 to 0.826 on Twitter but only to 0.540 on Gab ([AggregHate](https://arxiv.org/html/2506.19603v1)). Open conversational data is limited mostly to ConvoKit's Conversations Gone Awry, where CGA-CMV has 6,842 Reddit ChangeMyView conversations and 42,964 comments labelled by moderator removals ([ConvoKit CGA-CMV](https://convokit.cornell.edu/documentation/awry_cmv.html)). On Bluesky itself, a 2026 study of hateful cascades found 97.4 to 99.7% of reposters taking a hostile stance ([Bluesky cascades](https://arxiv.org/html/2606.18264)). No public user-level benchmark exists, so `pile_on` and `repeat_targeting` will be evaluated on the team's own corpus and on CGA-CMV as a pilot with confidence intervals.

## 5. Multimodal detection (v1 non-goal)

Images, memes and video are explicit non-goals for the first release. The evidence says the task is real but expensive: human accuracy on Hateful Memes is 84.7% ([Hateful Memes](https://ar5iv.labs.arxiv.org/html/2005.04790)); the best AUROC is 0.892 from a 55B PaLI-X model, which a CLIP-based method matches in accuracy after about four hours on two GPUs ([TRACE](https://arxiv.org/html/2504.17902v2)); zero-shot GPT-4o reaches 76.85% accuracy ([VLM study](https://arxiv.org/html/2505.00150)). Neither ShieldGemma 2 nor omni-moderation covers hate in images ([ShieldGemma 2 card](https://gemma.ai/models/shieldgemma/model-card-v2/); [OpenAI omni-moderation announcement](https://openai.com/index/upgrading-the-moderation-API-with-our-new-multimodal-moderation-model/)).

## 6. Failure modes

**Implicit hate.** On the Implicit Hate Corpus, BERT reaches 68.9 F1 on implicit-versus-not and 58.0 macro-F1 over six implicit categories; the best model missed 36.3% of incitement and 29.6% of white-grievance cases, and Wikidata or ConceptNet embeddings lowered macro-F1 ([ElSherief et al. 2021](https://aclanthology.org/2021.emnlp-main.29/)). ToxiGen's 274,186 statements are 98.2% implicit, against 26.1% in Founta's Twitter data ([ToxiGen](https://arxiv.org/abs/2203.09509)). Commercial APIs miss most of it: ToxiGen false-negative rates of 75.4% for Perspective, 63.9% for Azure and 33.2% for OpenAI Moderation, with implicit hate 19 to 28% of coded false negatives for every provider ([Lost in Moderation](https://arxiv.org/html/2503.01623v1)). Prompting helps in steps: Gemini 2.5-Flash's true-positive rate on ToxiGen rose from 42.2% zero-shot to 59.3% with chain-of-thought and 75.0% with a multi-agent design, with residual errors on stereotypes needing socio-political knowledge ([multi-agent study](https://arxiv.org/html/2601.09342v2)).

**Context.** Showing the parent comment changed perceived toxicity for only 5.2% of a Wikipedia Talk sample ([Pavlopoulos et al. 2020](https://aclanthology.org/2020.acl-main.396.pdf)) but for "most comments" in Reddit hate and counter-speech threads ([Yu et al. 2022](https://aclanthology.org/2022.naacl-main.433)). LLMs over-flag second-person address: Claude Haiku flagged 12% of non-toxic comments with no "you" but 51% of those with four or more, against 6% and 10% for crowd labels, and showing the parent made the false rise larger ([Yue & Vance 2026](https://arxiv.org/abs/2610.23446)). Quoted hate used to denounce it is failed on 67 to 85% of HateCheck counter-speech cases by BERT models and Perspective ([HateCheck](https://aclanthology.org/2021.acl-long.4/)).

**Dialect and identity-term bias.** A classifier trained on Davidson's data predicted 46.3% of African-American-English tweets as offensive versus 9.0% of white-aligned tweets ([Sap et al. 2019](https://aclanthology.org/P19-1163/)); across five datasets Black-aligned tweets landed in "hate" at 2.57x the white-aligned rate ([Davidson et al. 2019](https://aclanthology.org/W19-3504/)); classifiers trained on GPT-4 labels raise that to 2.7x against 2.2x for human labels ([Okpala & Cheng 2025](https://par.nsf.gov/servlets/purl/10612700)). Identity terms trigger false positives: 8.00% of Civil Comments are toxic overall but 28.38% of those mentioning "homosexual" are ([Borkan et al. 2019](https://ar5iv.labs.arxiv.org/html/1903.04561)); descriptive identity mentions were 9 to 35% of coded commercial false positives ([Lost in Moderation](https://arxiv.org/html/2503.01623v1)). HateCheck makes this concrete: Perspective scored 76.6% overall but 3.8% on negated hate, 28.4% on reclaimed slurs and 15.6% on counter speech quoting hate; BERT trained on Davidson scored 63.2% overall and 36.0% on non-hateful contrasts ([HateCheck](https://aclanthology.org/2021.acl-long.4/)). GPT-4 with explanations still underperforms BERT on the non-hateful functionalities because it keys on trigger words ([Detectors Lead, LLMs Follow](https://www.sciencedirect.com/science/article/pii/S0169023X25001302)), and simple debiasing left AAE disparities "approximately the same" ([2025 debiasing study](https://arxiv.org/html/2501.15430)).

**Adversarial obfuscation.** Whitespace removal drove word-level models' hate-class F1 to 0.00 and leetspeak took an LSTM to 0.19, while character-level models were "never completely broken" ([Gröndahl et al. 2018](https://ar5iv.labs.arxiv.org/html/1808.09115)); homoglyphs cut accuracy from 95% to 20% in a 2026 review ([Springer AI Review 2026](https://link.springer.com/article/10.1007/s10462-026-11548-z)); TextFooler reaches attack-success rates of 0.966 to 0.975 against Perspective, OpenAI Moderation and the cardiffnlp model, detectors lost roughly 25 F1 points from GPT-3.5-written to GPT-4-written hate, and model stealing makes evasion 13 to 21x faster ([HateBench](https://arxiv.org/html/2501.16750)). Defences that work: an inference-time canonicaliser cut the overall flip rate from 8.7% to 3.0% ([Baszta 2026](https://arxiv.org/pdf/2609.29266)), and ablating one vulnerable attention head recovered up to 70.4 points of adversarial accuracy at under 0.6 points clean cost ([attention-head study](https://arxiv.org/pdf/2509.12672)).

**Multilingual gap.** Fine-tuned AfroXLMR averaged 78.16 macro-F1 across 15 African languages against 62.69 for zero-shot GPT-4o ([AfriHate](https://arxiv.org/html/2501.08284)); a random day of Twitter showed that academic benchmarks "greatly overestimate real-world detection performance", especially outside European languages ([HateDay](https://arxiv.org/abs/2411.15462)). Hinglish sits around 0.835 F1 and 0.876 accuracy on a consolidated set ([multilingual survey 2026](https://arxiv.org/pdf/2603.19279)); IndoHateMix claims LLMs beat BERT-class models on code-mixed text, a claim the Hinglish stretch goal can test ([IndoHateMix](https://arxiv.org/abs/2506.12744)).

**Annotation subjectivity.** Beyond the agreement figures in section 1, conservatism predicted higher offensiveness ratings of AAE posts and racist-belief scores predicted lower ratings of anti-Black posts ([Sap et al. 2022](https://aclanthology.org/2022.naacl-main.431)); Le-Wi-Di argues disagreements "should be preserved rather than reconciled" ([Leonardelli et al. 2023](https://aclanthology.org/2023.semeval-1.314/)); Röttger et al. distinguish prescriptive from descriptive annotation ([Röttger et al. 2022](https://arxiv.org/pdf/2112.07475)); LLM annotators at scale reached human-comparable F1 at about 1/7 the cost while over-predicting the hostile class, 243 false positives versus 124 ([TikTok active-learning study](https://arxiv.org/html/2604.13899v1)).

**Temporal drift.** HALTT cites macro-F1 drops of roughly 10 to 15% on temporally distant data as everyday vocabulary becomes covert slurs ([HALTT](https://arxiv.org/html/2611.25862)); 6 of 20 models flipped labels more than 10% of the time when a target word was swapped for a 2020 to 2023 neologism ([Hatevolution](https://arxiv.org/html/2506.12148)); a Persian model scored above 88 macro-F1 on 2020 to 2022 data but mid-50s to mid-60s on 2013 to 2015 data, and training across all years stabilised it ([ParsHate](https://arxiv.org/pdf/2609.16393)).

## 7. How production systems are built, and the cascade evidence

Every production system found follows one skeleton: ingest, cheap classifier, confidence routing, action, appeal, feedback into training. Meta tests each AI system against "the decisions of Meta's most experienced reviewers", monitors after deployment and keeps humans on final appeal decisions ([Meta Transparency Center](https://transparency.meta.com/enforcement/detecting-violations/transforming-content-enforcement-with-AI/)). Reddit's LLM Harassment Filter exposes a Low/High strength knob, a 15-keyword allow-list and a "potential harassment" tag in the existing mod queue ([The Register](https://www.theregister.com/2024/03/07/reddit_introduces_aipowered_harassment_filter/)). Discord's AutoMod spam filter "is informed by spammy messages users have previously reported" ([Discord support](https://support.discord.com/hc/articles/4421269296535)), and Discord was an early tester of gpt-oss-safeguard ([OpenAI announcement](https://openai.com/index/introducing-gpt-oss-safeguard/)). Vendors sell the same shape: Checkstep routes cases "where the AI is less certain" to a human queue with policy versioning and DSA reporting ([Checkstep](https://www.checkstep.com/our-platform)). The one independent audit of a shipped filter found up to 94% of hateful messages bypassing Twitch AutoMod while up to 89.5% of benign messages using sensitive words in pedagogical contexts were blocked ([Twitch audit](https://arxiv.org/abs/2506.07667)).

Bluesky is structurally different: moderation is a labelling layer. Users subscribe to a labeler "as easily as you'd follow another account" and set each label to hide, warn or ignore ([Bluesky stackable moderation](https://bsky.social/about/blog/03-12-2024-stackable-moderation); [atproto moderation docs](https://raw.githubusercontent.com/bluesky-social/atproto/main/packages/api/docs/moderation.md)). Jetstream serves the full network with no authentication for the live tail, with collection and DID filters and cursor replay ([Jetstream docs](https://bsky.network/docs/jetstream/)); a posts-only zstd stream is about 850 MB per day and one instance served twelve consumers from a $5-a-month VPS ([jazco.dev](https://jazco.dev/2024/09/24/jetstream/)). Skyware's `@skyware/labeler` needs only an account, a domain and SSL ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)), and dontshowmethis already chains Jetstream to a local LLM to a Skyware labeler ([dontshowmethis](https://tangled.org/hailey.at/dontshowmethis)).

The cascade evidence: in GLiNER Guard a 147M encoder alone scored 66.2 F1 and an 8B LLM alone 85.8; escalating items below a 0.95 confidence threshold sent 43% of traffic to the LLM and recovered 77.4, and 0.99 sent 62% and recovered 81.1, with the encoder serving 51 to 54 requests per second against 1.3 for WildGuard ([GLiNER Guard](https://arxiv.org/html/2605.05277)). RAG over prior examples lowered GPT-4's F1 from 0.866 to 0.833 in gaming chat, so retrieval buys policy agility, not accuracy ([GOSU.ai study](https://arxiv.org/abs/2510.17924)). The economics are student-scale: an encoder runs at roughly 24 ms per request on CPU ([distillation recipe](https://arxiv.org/abs/2608.21570)), and the LLM tier lists at $0.05 input and $0.40 output per million tokens for gpt-5-nano ([OpenAI pricing](https://developers.openai.com/api/docs/pricing)), $0.10 and $0.50 for Claude Haiku 5.5 with cache hits at a tenth of input price ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)), and $0.17 and $0.36 for gpt-oss-safeguard-20b on Groq ([Groq models](https://console.groq.com/docs/models)), where the preview's limit of 3 requests per minute and 1,000 per day rules it out for the live path ([Groq rate limits](https://console.groq.com/docs/rate-limits)).

Automated enforcement at scale has visible error. TikTok removed about 112M items in H2 2025, 93.8% automatically, at self-reported precision 97.6% ([TikTok DSA report](https://newsroom.tiktok.com/digital-services-act-our-seventh-transparency-report-on-content-moderation-in-europe?lang=en-150)), yet about 1.3M reinstatements mean 43% of appealed decisions were wrong ([CDT review](https://cdt.org/wp-content/uploads/2026/11/Prevailing-Risks-Minimal-Mitigation-Review-of-Systemic-Risks-and-Latest-Risk-Assessment-Reports-under-the-EU-Digital-Services-Act-.pdf)), and the EU's Article 21 dispute body disagreed with platforms in 70% of hate-speech leave-up cases ([Appeals Centre Europe](https://www.appealscentre.eu/wp-content/uploads/2026/05/Transparency-Report-May-2026-English.pdf)). Moderators report that "it was not the accuracy of the tool that mattered most, but rather whether the same moderators retained ultimate control over the final decision" ([Facebook groups study](https://arxiv.org/pdf/2610.05470)). Of 144 assessed former Kenyan Facebook moderators, 81% were classed as having severe PTSD ([RNZ/AFP](https://www.rnz.co.nz/news/world/537426/facebook-inflicted-lifelong-trauma-on-kenyan-content-moderators-campaigners-say)).

## 8. Regulation as of 1 December 2026

- **EU Digital Services Act.** Article 17 requires a statement of reasons for each moderation decision, including whether automated means were used; Article 15 transparency reports must include "the accuracy and rate of error of their automated content moderation systems", annually since 17 February 2024 and six-monthly for VLOPs; statements of reasons flow to a public Transparency Database live since 25 September 2023 ([European Commission](https://digital-strategy.ec.europa.eu/en/policies/dsa-brings-transparency)). X was fined EUR 120M on 5 December 2025 and total DSA fines reached EUR 870M by mid-2026 ([DSA Enforcement Tracker](https://socialmediatransparency.org/dsa-tracker)). The Article 40 delegated act on vetted-researcher data access was adopted on 2 July 2025 ([EUR-Lex](https://eur-lex.europa.eu/eli/reg_del/2025/2050/oj)).
- **UK Online Safety Act 2023.** Illegal-content duties have applied since March 2025, with fines up to GBP 18M or 10% of global turnover ([Online Safety Act 2023](https://en.wikipedia.org/wiki/Online_Safety_Act_2023)); the notes flag that Ofcom's primary pages could not be fetched, so these dates come from secondary sources.
- **India IT Rules 2026 amendment.** Notified 10 February 2026 and in force 20 February 2026, it cut takedown windows to 3 hours for court or government orders, 36 hours for unlawful content and 2 hours for intimate or morphed imagery, with grievance resolution in 7 days, and preserved safe harbour for removals made "through automated tools" ([Chambers](https://chambers.com/articles/government-notifies-information-technology-amendment-rules-2026)).
- **United States.** Section 230 remains in force; sunset bills such as H.R. 6746 sit in committee ([H.R. 6746](https://www.congress.gov/bill/119th-congress/house-bill/6746)). The TAKE IT DOWN Act's 48-hour removal duty for non-consensual intimate imagery took effect on 19 May 2026 with FTC civil penalties up to USD 53,088 per violation ([FTC](https://www.ftc.gov/media/ftc-enforces-compliance-take-it-down-act)).
- **Platform policies diverge.** Meta renamed hate speech "Hateful Conduct" on 7 January 2025 and removed restrictions on immigration and gender-identity speech ([CNN](https://www.cnn.com/2025/01/07/tech/meta-hateful-conduct-policy-update-fact-check/index.html)), while Discord lists the broadest protected attributes and grants exceptions for reclaimed language and satire ([Discord policy explainer](https://discord.com/safety/hateful-conduct-policy-explainer)); the [Moderation policy](08-moderation-policy.md) sits between these.

## 9. Implications for this project

| Finding | Design decision in the brief |
|---|---|
| Encoders win in-domain at about 1/260th the cost; LLMs win off-distribution and can explain (sections 2.1, 2.2) | Stage 3 Fast tier is a multi-head encoder fine-tuned from `cardiffnlp/twitter-roberta-base-hate-latest`; Stage 5 Policy reasoner is an LLM run only on the `escalate` band |
| Cascades recover most LLM accuracy at 43 to 62% escalation (section 7) | Stage 4 Confidence router with `pass`, `escalate` and `auto_label` bands; Gate 6 reports cost and latency at two thresholds |
| Labels are "effectively different tasks" with alpha near 0.45 (section 1) | Separate `hate3`, `toxic`, `harass_type` and `severity` heads; soft labels and at least three annotators for the own corpus |
| Structured span explanations help moderators; fluent free text increases over-reliance (section 3) | `rationale` head trained on HateXplain spans; the reasoner returns a one-sentence `rationale` and a `policy_clause`, never an essay |
| Policy-as-prompt flips exemptions without retraining (section 3) | `policy/policy.md` is a versioned text file used verbatim as the reasoner prompt |
| Harassment is a session-level phenomenon that per-post scoring misses (section 4) | Stage 6 Harassment aggregator computes `pile_on` and `repeat_targeting` over (author, target) pairs and reply threads reconstructed from `reply.parent` and `reply.root` |
| Implicit hate, negation, reclaimed slurs, counter speech and dialect bias fail in every model (section 6) | Gates 2 and 3 are release gates; HateCheck is never trained on; router thresholds are set per target group |
| Cheap obfuscation breaks word-level models and canonicalisers repair most of it (section 6) | Stage 2 Normalisation folds homoglyphs, de-leets and repairs spacing before any model sees text |
| Labels decay 10 to 15 points over years and APIs drift between releases (sections 2.2, 6) | Gate 4 temporal slice; weekly neologism drift suite; `gpt-oss-safeguard-20b` kept as the reproducible open-weights configuration |
| 43% of appealed removals were wrong and moderators value control over accuracy (section 7) | Bluesky labels `warn` by default and `hide` on opt-in, never delete; review queue with strength knob, allow-list, appeals and write-back |
| DSA Articles 15 and 17 require per-decision reasons and error rates (section 8) | Stage 8 Audit log shaped after Article 17; weekly reports of HateCheck accuracy, subgroup AUCs and reviewer overturn rate |
| 81% severe PTSD among assessed moderators (section 7) | Span highlights and triage order in the queue; session caps for annotators in the [Annotation guidelines](09-annotation-guidelines.md) and [Ethics, privacy and compliance](11-ethics-privacy-compliance.md) |
| Bluesky is free to read and to act on; X, Reddit, Telegram and Perspective are closed or closing (section 7; [Data plan](05-data-plan.md)) | Bluesky primary via Jetstream and a Skyware labeler; Discord secondary; X/Twitter, Reddit, Telegram and Perspective API excluded |
| Meme detection needs 55B models or dedicated CLIP tuning (section 5) | Images, memes and video are v1 non-goals |
| The multilingual gap is 15 to 25 points and architecture-independent (section 6) | English-first; Hinglish code-mixed support is a named stretch goal only |

## References

1. Yin & Zubiaga 2021, Towards generalisable hate speech detection — https://ar5iv.labs.arxiv.org/html/2102.08886
2. Davidson et al. 2017, Automated hate speech detection and the problem of offensive language — https://ar5iv.labs.arxiv.org/html/1703.04009
3. Pérez et al., HatEval system paper — https://ar5iv.labs.arxiv.org/html/2011.13238
4. Zampieri et al. 2019, OffensEval 2019 overview — https://ar5iv.labs.arxiv.org/html/1903.08983
5. Founta et al. 2018, Large scale crowdsourcing of Twitter abusive behavior — https://ar5iv.labs.arxiv.org/html/1802.00393
6. Hugging Face dataset card, google/civil_comments — https://huggingface.co/datasets/google/civil_comments
7. Golbeck et al. 2017, A large labeled corpus for online harassment research — https://www.springerprofessional.de/doi/10.1145/3091478.3091509
8. Yi & Zubiaga 2023, Session-based cyberbullying detection survey — https://www.arxiv.org/abs/2207.10639
9. Hosseinmardi et al. 2015, Instagram cyberbullying sessions — https://ar5iv.labs.arxiv.org/html/1508.06257
10. Kennedy et al. 2020, Constructing interval variables via faceted Rasch measurement (Measuring Hate Speech) — https://arxiv.org/abs/2009.10277
11. Mathew et al. 2021, HateXplain — https://ar5iv.labs.arxiv.org/html/2012.10289
12. Hugging Face dataset card, allenai/social_bias_frames — https://huggingface.co/datasets/allenai/social_bias_frames
13. ElSherief et al. 2021, Latent Hatred (ar5iv) — https://ar5iv.labs.arxiv.org/html/2109.05322
14. Multilingual hate speech survey, March 2026 — https://arxiv.org/pdf/2603.19279
15. Hugging Face model card, cardiffnlp/twitter-roberta-base-hate-latest — https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest
16. SRA: supervised rationale attention, 2025 — https://arxiv.org/html/2511.07065
17. BERT-MRP: masked rationale prediction — https://arxiv.org/abs/2211.00243
18. HIPPO, 2026 — https://arxiv.org/html/2608.25605
19. OffensEval 2023: offensive language identification in the age of LLMs — https://www.cambridge.org/core/journals/natural-language-engineering/article/offenseval-2023-offensive-language-identification-in-the-age-of-large-language-models/2605A4C9E45354D36C0B732B49DB8CA3
20. Detoxify README — https://github.com/unitaryai/detoxify
21. To Jev or Not, 2026 — https://arxiv.org/html/2610.03324
22. JVLC 2025, LoRA-tuned LLMs vs encoders vs zero-shot APIs — https://ksiresearch.org/jvlc/journal/JVLC2025N3/JVLC081.pdf
23. Reddit moderation with fine-tuned small LMs — https://arxiv.org/html/2410.13155v2
24. GOSU.ai gaming-chat toxicity study — https://arxiv.org/abs/2510.17924
25. Hatevolution — https://arxiv.org/html/2506.12148
26. ChatGPT for hate speech detection study — https://arxiv.org/html/2401.03346v1
27. Hugging Face model card, meta-llama/Llama-Guard-4-12B — https://huggingface.co/meta-llama/Llama-Guard-4-12B
28. Hugging Face model card, openai/gpt-oss-safeguard-20b — https://huggingface.co/openai/gpt-oss-safeguard-20b
29. OpenAI, Introducing gpt-oss-safeguard — https://openai.com/index/introducing-gpt-oss-safeguard/
30. Contextual Policy Engine — https://arxiv.org/html/2508.06204v1
31. Perspective API sunset notice — https://perspectiveapi.com/
32. HateBench (USENIX Security 2025) — https://arxiv.org/html/2501.16750
33. Class-RAG (Meta) — https://arxiv.org/html/2410.14881v2
34. Calabrese et al. 2024, structured explanations for moderators — https://arxiv.org/html/2406.04106
35. Wang et al. 2023, GPT-3 explanations in hate speech evaluation — https://arxiv.org/pdf/2305.17680
36. Zhang et al. 2023, BIASX — https://aclanthology.org/2023.emnlp-main.300.pdf
37. Processing fluency and over-reliance, ACM 2026 — https://dl.acm.org/doi/full/10.1145/3834580.3838739
38. TRAC 2024 Amharic hate speech benchmark — https://aclanthology.org/2024.trac-1.17.pdf
39. Private-message harassment detection with LLMs, Dec 2025 — https://arxiv.org/html/2512.14700
40. Graphically Speaking — https://arxiv.org/abs/2504.01902v1
41. AggregHate (Social Hatred) — https://arxiv.org/html/2506.19603v1
42. ConvoKit Conversations Gone Awry, CMV — https://convokit.cornell.edu/documentation/awry_cmv.html
43. Hateful cascades on Bluesky, 2026 — https://arxiv.org/html/2606.18264
44. Kiela et al. 2020, Hateful Memes — https://ar5iv.labs.arxiv.org/html/2005.04790
45. TRACE, 2025 — https://arxiv.org/html/2504.17902v2
46. Zero-shot VLMs on Hateful Memes — https://arxiv.org/html/2505.00150
47. ShieldGemma 2 model card — https://gemma.ai/models/shieldgemma/model-card-v2/
48. OpenAI, upgrading the Moderation API — https://openai.com/index/upgrading-the-moderation-API-with-our-new-multimodal-moderation-model/
49. ElSherief et al. 2021, Latent Hatred (ACL Anthology) — https://aclanthology.org/2021.emnlp-main.29/
50. Hartvigsen et al. 2022, ToxiGen — https://arxiv.org/abs/2203.09509
51. Hartmann et al. 2025, Lost in Moderation — https://arxiv.org/html/2503.01623v1
52. Community-driven multi-agent implicit hate detection, 2026 — https://arxiv.org/html/2601.09342v2
53. Pavlopoulos et al. 2020, Toxicity detection: does context really matter? — https://aclanthology.org/2020.acl-main.396.pdf
54. Yu, Blanco & Hong 2022 — https://aclanthology.org/2022.naacl-main.433
55. Yue & Vance 2026, LLM over-flagging of second-person address — https://arxiv.org/abs/2610.23446
56. Röttger et al. 2021, HateCheck — https://aclanthology.org/2021.acl-long.4/
57. Sap et al. 2019, The risk of racial bias in hate speech detection — https://aclanthology.org/P19-1163/
58. Davidson, Bhattacharya & Weber 2019 — https://aclanthology.org/W19-3504/
59. Okpala & Cheng 2025, LLM annotation bias — https://par.nsf.gov/servlets/purl/10612700
60. Borkan et al. 2019, Nuanced metrics for measuring unintended bias — https://ar5iv.labs.arxiv.org/html/1903.04561
61. Detectors Lead, LLMs Follow (DKE 2025) — https://www.sciencedirect.com/science/article/pii/S0169023X25001302
62. Debiasing RoBERTa hate classifiers, 2025 — https://arxiv.org/html/2501.15430
63. Gröndahl et al. 2018, All you need is "love" — https://ar5iv.labs.arxiv.org/html/1808.09115
64. Springer AI Review 2026, adversarial attacks on LLM toxicity detection — https://link.springer.com/article/10.1007/s10462-026-11548-z
65. Baszta 2026, inference-time canonicaliser — https://arxiv.org/pdf/2609.29266
66. Attention-head ablation for adversarial robustness — https://arxiv.org/pdf/2509.12672
67. AfriHate — https://arxiv.org/html/2501.08284
68. HateDay — https://arxiv.org/abs/2411.15462
69. IndoHateMix — https://arxiv.org/abs/2506.12744
70. Sap et al. 2022, Annotators with attitudes — https://aclanthology.org/2022.naacl-main.431
71. Leonardelli et al. 2023, SemEval Le-Wi-Di — https://aclanthology.org/2023.semeval-1.314/
72. Röttger et al. 2022, Two contrasting data annotation paradigms — https://arxiv.org/pdf/2112.07475
73. German TikTok active-learning and LLM-labelling study, 2026 — https://arxiv.org/html/2604.13899v1
74. HALTT diachronic hate lexicon — https://arxiv.org/html/2611.25862
75. ParsHate — https://arxiv.org/pdf/2609.16393
76. Meta Transparency Center, Transforming content enforcement with AI — https://transparency.meta.com/enforcement/detecting-violations/transforming-content-enforcement-with-AI/
77. The Register, Reddit harassment filter — https://www.theregister.com/2024/03/07/reddit_introduces_aipowered_harassment_filter/
78. Discord Support, AutoMod FAQ — https://support.discord.com/hc/articles/4421269296535
79. Checkstep platform — https://www.checkstep.com/our-platform
80. Twitch AutoMod audit — https://arxiv.org/abs/2506.07667
81. Bluesky, Stackable moderation — https://bsky.social/about/blog/03-12-2024-stackable-moderation
82. atproto API moderation docs — https://raw.githubusercontent.com/bluesky-social/atproto/main/packages/api/docs/moderation.md
83. Jetstream documentation — https://bsky.network/docs/jetstream/
84. jazco.dev, Jetstream — https://jazco.dev/2024/09/24/jetstream/
85. Skyware labeler getting started — https://skyware.js.org/guides/labeler/introduction/getting-started/
86. dontshowmethis — https://tangled.org/hailey.at/dontshowmethis
87. GLiNER Guard — https://arxiv.org/html/2605.05277
88. CPU-deployable safety classification distillation recipe — https://arxiv.org/abs/2608.21570
89. OpenAI API pricing — https://developers.openai.com/api/docs/pricing
90. Anthropic pricing — https://platform.claude.com/docs/en/about-claude/pricing
91. Groq models — https://console.groq.com/docs/models
92. Groq rate limits — https://console.groq.com/docs/rate-limits
93. TikTok seventh DSA transparency report — https://newsroom.tiktok.com/digital-services-act-our-seventh-transparency-report-on-content-moderation-in-europe?lang=en-150
94. CDT, Prevailing Risks, Minimal Mitigation (Nov 2026) — https://cdt.org/wp-content/uploads/2026/11/Prevailing-Risks-Minimal-Mitigation-Review-of-Systemic-Risks-and-Latest-Risk-Assessment-Reports-under-the-EU-Digital-Services-Act-.pdf
95. Appeals Centre Europe transparency report, May 2026 — https://www.appealscentre.eu/wp-content/uploads/2026/05/Transparency-Report-May-2026-English.pdf
96. Facebook group moderation study, 2026 — https://arxiv.org/pdf/2610.05470
97. RNZ/AFP, Kenyan content moderators — https://www.rnz.co.nz/news/world/537426/facebook-inflicted-lifelong-trauma-on-kenyan-content-moderators-campaigners-say
98. European Commission, DSA brings transparency — https://digital-strategy.ec.europa.eu/en/policies/dsa-brings-transparency
99. DSA Enforcement Tracker — https://socialmediatransparency.org/dsa-tracker
100. Delegated Regulation (EU) 2025/2050 — https://eur-lex.europa.eu/eli/reg_del/2025/2050/oj
101. Online Safety Act 2023 (Wikipedia) — https://en.wikipedia.org/wiki/Online_Safety_Act_2023
102. Chambers, IT Amendment Rules 2026 — https://chambers.com/articles/government-notifies-information-technology-amendment-rules-2026
103. H.R. 6746 — https://www.congress.gov/bill/119th-congress/house-bill/6746
104. FTC, TAKE IT DOWN Act enforcement — https://www.ftc.gov/media/ftc-enforces-compliance-take-it-down-act
105. CNN, Meta hateful conduct policy update — https://www.cnn.com/2025/01/07/tech/meta-hateful-conduct-policy-update-fact-check/index.html
106. Discord hateful conduct policy explainer — https://discord.com/safety/hateful-conduct-policy-explainer
