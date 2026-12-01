# Project charter

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This charter states why the AI-Based Social Media Hate Speech and Harassment Detection project exists, what it will and will not deliver by the end of May 2027, who it is for, who does what, and how the team will know it is finished. Every team member, course assessor and stakeholder should read it first; the detailed plans live in [Requirements](03-requirements.md), [Architecture](04-architecture.md), [Data plan](05-data-plan.md), [Model plan](06-model-plan.md), [Evaluation plan](07-evaluation-plan.md) and the [Roadmap](10-roadmap.md).

## Problem statement

Single-post toxicity classifiers are a solved-looking problem that is not solved. Accuracy on the hard benchmarks has been flat for five years, every published system fails on implicit hate, missing context, dialect, cheap obfuscation and drift, and none of the student projects surveyed in the notes ships a review queue, an appeal route or user-level pattern detection. At the same time, the platforms a student team could study in 2023 have closed their doors, while regulators now demand a stated reason, an automation flag and an appeal path for every moderation decision. The team's task is therefore not to train another classifier but to build a small, honest, auditable moderation cascade for Bluesky (with a Discord bot as a secondary target) that labels rather than deletes, keeps humans in control, and measures itself against six public evaluation gates.

## Background

**The benchmark plateau.** The best off-the-shelf English encoder, `cardiffnlp/twitter-roberta-base-hate-latest`, reports macro-F1 0.753 averaged over 13 datasets, ranging from 0.925 on Davidson to 0.565 on HatEval ([model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest)). On three-class HateXplain the best classifier is still BERT-MRP at 0.699 macro-F1 and 0.862 AUROC ([BERT-MRP](https://arxiv.org/abs/2211.00243)), and the 2026 HIPPO paper's literature-best column confirms nothing has moved past 69.9 ([HIPPO](https://arxiv.org/html/2608.25605)). Zero-shot frontier LLMs trail fine-tuned models in-domain by 8 to 12 accuracy points (82.45% for DeepSeek-chat versus 91.16% for fine-tuned BERT-base) ([JVLC 2025](https://ksiresearch.org/jvlc/journal/JVLC2025N3/JVLC081.pdf)) and cost about 260 times more per message ($1,400 per million for GPT-4 versus $5 for DistilBERT) ([GOSU.ai study](https://arxiv.org/abs/2510.17924)). Cascades take the best of both: escalating items below a 0.95 confidence threshold sent 43% of traffic to the LLM and recovered F1 77.4 against 66.2 encoder-only and 85.8 LLM-only ([GLiNER Guard](https://arxiv.org/html/2605.05277)).

**Where systems fail.** On the Implicit Hate Corpus, BERT reaches only 68.9 F1 on implicit-versus-not and 58.0 macro-F1 across six implicit categories ([ElSherief et al.](https://aclanthology.org/2021.emnlp-main.29/)); Perspective misses 75.4% of ToxiGen implicit hate ([Lost in Moderation](https://arxiv.org/html/2503.01623v1)). On HateCheck, Perspective scores 3.8% on negated hate, 28.4% on reclaimed slurs and 15.6% on counter speech quoting hate ([HateCheck](https://aclanthology.org/2021.acl-long.4/)). A classifier trained on Davidson's data flagged 46.3% of African-American-English tweets as offensive versus 9.0% of white-aligned tweets ([Sap et al. 2019](https://aclanthology.org/P19-1163/)). A DistilBERT trained on Measuring Hate Speech drops to 0.429 macro-F1 on DynaHate and 0.273 on HateCheck ([To Jev or Not](https://arxiv.org/html/2610.03324)), and hateful-label macro-F1 fell from 0.506 on 2017 posts to 0.365 on 2022 posts for a DynaHate-tuned RoBERTa ([Hatevolution](https://arxiv.org/html/2506.12148)). Whitespace removal drove word-level models' hate-class F1 to 0.00 ([Gröndahl et al.](https://ar5iv.labs.arxiv.org/html/1808.09115)) and TextFooler reaches attack-success rates of 0.966 to 0.975 against Perspective, OpenAI Moderation and the cardiffnlp model ([HateBench](https://arxiv.org/html/2501.16750)).

**Data doors closing.** X charges $0.005 per post read with no free lookups ([X pricing](https://docs.x.com/x-api/getting-started/pricing)); Reddit stopped accepting new public Data API requests on 31 October 2026 and closes remaining access in March 2027 ([TechCrunch](https://techcrunch.com/2026/09/30/reddit-is-killing-rss-feeds-ending-public-api-access-because-of-ai-bots/)); Perspective API ends service after 31 December 2026 ([perspectiveapi.com](https://perspectiveapi.com/)); Telegram's bot terms prohibit data collection aimed at large datasets or machine learning ([Telegram ToS](https://telegram.org/tos/bot-developers?setln=en)). Bluesky's Jetstream, by contrast, needs no authentication for the live tail and serves the full network with cursor replay ([Jetstream docs](https://bsky.network/docs/jetstream/)); a posts-only zstd stream is about 850 MB per day and one instance ran on a $5-a-month VPS ([jazco.dev](https://jazco.dev/2024/09/24/jetstream/)), and anyone can run a labeler users subscribe to with per-label hide, warn or ignore settings ([Bluesky blog](https://bsky.social/about/blog/03-12-2024-stackable-moderation)). Discord bots read message content self-serve below 10,000 users ([Discord docs](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review)).

**Regulation.** The EU Digital Services Act requires a statement of reasons for each moderation decision including whether automated means were used (Article 17) and transparency reports with "the accuracy and rate of error" of automated systems (Article 15) ([European Commission](https://digital-strategy.ec.europa.eu/en/policies/dsa-brings-transparency)). X was fined EUR 120M on 5 December 2025 and total DSA fines reached EUR 870M by mid-2026 ([DSA Enforcement Tracker](https://socialmediatransparency.org/dsa-tracker)); UK Online Safety Act fines run to GBP 18M or 10% of turnover ([Online Safety Act](https://en.wikipedia.org/wiki/Online_Safety_Act_2023)). Automated enforcement is error-prone at the margins: TikTok removed 93.8% of 112M items automatically at a self-reported 97.6% precision ([TikTok newsroom](https://newsroom.tiktok.com/digital-services-act-our-seventh-transparency-report-on-content-moderation-in-europe?lang=en-150)), yet 43% of appealed decisions were reversed ([CDT review](https://cdt.org/wp-content/uploads/2026/11/Prevailing-Risks-Minimal-Mitigation-Review-of-Systemic-Risks-and-Latest-Risk-Assessment-Reports-under-the-EU-Digital-Services-Act-.pdf)) and the EU's Article 21 dispute body disagreed with platforms in 70% of hate-speech leave-up cases ([Appeals Centre Europe](https://www.appealscentre.eu/wp-content/uploads/2026/05/Transparency-Report-May-2026-English.pdf)). Moderator research adds that retaining final control matters more than raw accuracy ([Facebook groups study](https://arxiv.org/pdf/2610.05470)). These facts, taken together, are why the project labels rather than deletes and keeps humans in the loop.

## Goals and measurable objectives

Each goal maps to one of the six evaluation gates defined in the [Evaluation plan](07-evaluation-plan.md). A release is a release only when all six are reported in a single table.

| Goal | Objective | Gate |
|---|---|---|
| G1. Credible in-domain accuracy | Fast tier macro-F1 at least 0.68 on 3-class HateXplain and at least 0.80 on OLID-style offensive data, with AUROC reported | 1. In-domain |
| G2. Pass the functional tests others fail | HateCheck overall accuracy at least 80%, with separate lines for negated hate, reclaimed slurs, counter speech and neutral identity mentions; HateCheck never used for training | 2. Functional |
| G3. Audited fairness | Jigsaw Subgroup, BPSN and BNSP AUCs on the 24 Civil Comments identity columns with the p = -5 power mean, plus an AAE-vs-SAE false-positive-rate comparison | 3. Fairness |
| G4. Honest generalisation | Cross-dataset macro-F1 on a fully held-out dataset and on a temporal slice; the drop is reported, not hidden | 4. Generalisation |
| G5. Catch what per-post models cannot | Positive-class F1 and PR-AUC for `pile_on` and `repeat_targeting` on the team's own thread corpus and on ConvoKit CGA-CMV at realistic prevalence | 5. Harassment |
| G6. A defensible systems story | Cost, median and p95 latency per 1,000 posts for encoder-only, cascade at two thresholds and LLM-only; escalation rate; reviewer overturn rate; fast tier p95 under 50 ms on CPU | 6. Systems |

## Scope and non-goals for v1

In scope: English text posts on Bluesky read from Jetstream and acted on through a Skyware labeler; the same classifier and queue reused by a discord.py bot in servers the team controls; the eight-stage pipeline (1. Ingestion, 2. Normalisation, 3. Fast tier, 4. Confidence router, 5. Policy reasoner, 6. Harassment aggregator, 7. Action and review, 8. Audit log and monitoring); a Next.js moderator dashboard; and a written, versioned moderation policy.

Explicit non-goals for v1: X/Twitter, Reddit and Telegram as data sources or action targets; images and memes; video; non-English text; LoRA-tuned small LLMs in the live path (ablation only); Llama Guard and Perspective API as components; deletion of content on Bluesky. Hinglish code-mixed support is a named stretch goal only and must not displace the core.

## Deliverables

1. Code: the repository laid out as in the [README](../README.md), with CI on GitHub Actions and Docker Compose for local services.
2. Models: the fast-tier multi-head encoder (ONNX INT8 export) and its DeBERTa-v3-base challenger, with MLflow runs.
3. Datasets: manifests with checksums for every public set used, plus the de-identified Bluesky thread corpus with soft labels.
4. Dashboard: the Next.js review queue with keyboard triage, span highlights, cited clause, confidence, strength knob, allow-list and appeals.
5. Labeler: a running Skyware labeler whose `warn` labels are visible to subscribed accounts, and the Discord bot.
6. Report: the final write-up with the six-gate table and the cascade ablation.
7. Model card: licences, training data, gate results and known failure modes.
8. Datasheet: sources, procedures, annotator agreement and aggregate annotator attitudes for the own corpus.

## Users and stakeholders

- Volunteer moderators: triage the queue, confirm or overturn decisions, handle appeals. Their time and wellbeing are the binding human constraint.
- Bluesky users who subscribe to the labeler: see `warn` by default and may opt in to `hide`; they can appeal a label and can unsubscribe at any time.
- Discord server admins: configure the bot's strict threshold and allow-list in their own servers; receive `timeout` or `delete` actions only above the strict threshold.
- Researchers: reuse the evaluation harness, the cascade ablation, the drift suite and the de-identified corpus.
- Course assessors: judge the project on the six gates, the reproducibility of the scripts and the quality of the write-up.

## Team roles

Roles are responsibilities, not people; one person may hold two, and every role has a named deputy by the end of Phase 0.

- Research lead: owns the research questions, the evaluation gates, the literature review and the final report.
- ML engineer: owns the fast tier, augmentation, export and the reasoner prompt and provider adapters.
- Backend engineer: owns ingestion, normalisation, the FastAPI service, the aggregator, the audit log and the VPS.
- Frontend engineer: owns the Next.js dashboard, keyboard triage, span highlights and the appeals flow.
- Data and annotation lead: owns dataset manifests, the annotation guideline, the own corpus, inter-annotator agreement and annotator wellbeing.
- Ethics and compliance owner: owns the ethics review, pseudonymisation, the DSA-shaped audit fields, licence tracking, the datasheet and the model card.

## Timeline summary

| Phase | Window | Exit gate (from the report) |
|---|---|---|
| Phase 0: Harness and baselines | 1 to 21 Dec 2026 | Baseline table reproduced within a few points of published numbers; policy v1 and guideline v1 written |
| Phase 1: Fast tier | Jan 2027 | Meets in-domain, functional and fairness gates; p95 latency under 50 ms on CPU |
| Phase 2: Reasoner and cascade | Feb 2027 | Cascade recovers most of LLM-only accuracy at under 40% escalation; cost per 1k posts documented |
| Phase 3: Live pipeline and queue | Mar 2027 | Labels visible to subscribed accounts; queue handles a day of flagged traffic; audit log produces Article 17 fields |
| Phase 4: Harassment layer and monitoring | Apr 2027 | Positive-class F1 and PR-AUC reported at realistic prevalence; drift report runs unattended |
| Phase 5: Hardening and write-up | May 2027 | All six gates in one table; reproducible scripts; de-identified release |

Week-level detail is in the [Roadmap](10-roadmap.md).

## Budget

The project is designed to run on free tiers plus a small VPS. Hugging Face's CPU Basic Space (2 vCPU, 16 GB) is free and ZeroGPU is free for bursts, with a T4 at $0.40 per hour if ever needed ([HF pricing](https://huggingface.co/pricing)); Kaggle's GPU allowance is reported by third parties at about 30 hours per week ([aimultiple](https://aimultiple.com/free-cloud-gpu)), and Colab states its resources "are not guaranteed and not unlimited" ([Colab FAQ](https://research.google.com/colaboratory/faq.html)), so training must checkpoint.

| Item | Basis | Estimate |
|---|---|---|
| Fast-tier demo hosting | HF Space CPU Basic, free ([HF pricing](https://huggingface.co/pricing)) | $0 |
| Training | Kaggle and Colab free GPU | $0 |
| VPS for labeler and API | Roughly $5 per month, as used for a Jetstream instance ([jazco.dev](https://jazco.dev/2024/09/24/jetstream/)); Skyware needs an account, a domain and SSL ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)) | $5 per month from Feb 2027, about $20 to $30 total; the domain is not priced in the notes, so the compliance owner prices one with a registrar in Phase 2 and adds it here |
| LLM API, batch experiments | The notes' arithmetic (300 input and 30 output tokens per post) gives $2.70 per 100,000 posts on gpt-5-nano at $0.05/$0.40 per million tokens ([OpenAI pricing](https://developers.openai.com/api/docs/pricing)) and $4.50 on Claude Haiku 5.5 at $0.10/$0.50 ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)). Four LLM-only passes over roughly 12,000 evaluation items is about 50,000 calls | About $1.35 to $2.25 at list; halved with batch endpoints |
| LLM API, live path | Escalating up to 800 posts a day for 90 days is about 72,000 calls | About $2 to $3.50 at list; the policy prompt is cached, and cache hits cost a tenth of input price on Haiku 5.5 ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)) |
| Open reasoner | gpt-oss-safeguard-20b on free GPU; Groq's hosted preview is $0.17/$0.36 per million tokens ([Groq models](https://console.groq.com/docs/models)) but limited to 3 requests per minute and 1,000 per day on the Developer plan ([Groq rate limits](https://console.groq.com/docs/rate-limits)) | $0 to $2 for spot checks |
| Reference signal | OpenAI `omni-moderation-latest` is free ([OpenAI pricing](https://developers.openai.com/api/docs/pricing)) | $0 |

Ceiling: $50 for all LLM API spend across the project (Anthropic's minimum credit purchase is $5 ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing))) and about $100 in total cash. Any single day above $2 of API spend triggers an alert to the research lead.

## Assumptions

- Jetstream remains free and unauthenticated through May 2027, and the project's consumer stays well below any undocumented rate limit.
- At least three team members can annotate, and the ethics review is approved before own-corpus annotation starts in Phase 4.
- Gated datasets (ToxiGen, Implicit Hate Corpus) are approved within days; the notes report HF gating is "usually approved automatically or within days" but give no current latency ([datasets notes](https://huggingface.co/datasets/toxigen/toxigen-data)).
- Hosted LLM prices and behaviour may change without notice; the open-weights reasoner and the shared prompt are the hedge.
- The cascade threshold results reported in the literature come from LLM-safety benchmarks and gaming chat, not social-media hate data; the team's own numbers are findings, not assumptions.

## Constraints

- No deletion on Bluesky; labels only, reversible and user-controlled.
- HateCheck is test-only, always.
- Raw text with identifiers is never redistributed; storage keeps text and timestamps, strips handles and pseudonymises authors.
- Calibrated scores are not exposed to end users, because model stealing makes evasive generation 13 to 21 times faster ([HateBench](https://arxiv.org/html/2501.16750)).
- All experiments reported in the write-up must be reproducible from seeds, dataset manifests and MLflow runs on free GPU.
- Six months, a part-time student team, and a cash ceiling of about $100.

## Definition of done

The project is done when the six-gate table is produced by one command from the repository on free hardware and meets every threshold in the goals table above; when a subscribed Bluesky account can see `warn` labels emitted by the team's labeler and a Discord test server receives bot actions only above its strict threshold; when the review queue has processed at least one full day of flagged traffic with reviewer decisions written back to the training store and every decision carries a DSA Article 17-shaped audit record; when the weekly drift report has run unattended for at least four consecutive weeks; and when the report, model card, datasheet and de-identified corpus are released with licences and checksums, so that a stranger with the README and a Kaggle account could reproduce the headline numbers.
