# Roadmap and phase plan

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This is the working plan from 1 December 2026 to the end of May 2027: six phases, each with week-by-week tasks, an owner role, dependencies, an exit gate restated as a checklist, and a list of what to cut first if the phase runs late. The research lead keeps it current; everyone reads the section for the phase they are in. Phase windows and exit gates are copied from the research report and must not be renamed. Requirements referenced as FR and NFR are in the [Requirements specification](03-requirements.md); gates are in the [Evaluation plan](07-evaluation-plan.md); risks are in the [Risk register](12-risk-register.md).

## Overview

| Phase | Window | Build | Exit gate |
|---|---|---|---|
| 0. Harness and baselines | 1–21 Dec 2026 | Load the core datasets, write the shared label schema, stand up the evaluation harness (macro-F1, AUROC, HateCheck, subgroup AUCs, cross-dataset, cost/latency), run cardiffnlp, Detoxify and omni-moderation as baselines, draft the written policy and the annotation guideline, set up de-identified storage | Baseline table reproduced within a few points of published numbers; policy v1 and guideline v1 written |
| 1. Fast tier | Jan 2027 | Fine-tune the multi-head encoder on the union, add rationale and target heads, adversarial and EDA augmentation, ONNX INT8 export, free CPU Space deployment, first HateCheck and bias audit | Meets in-domain, functional and fairness gates; p95 latency under 50 ms on CPU |
| 2. Reasoner and cascade | Feb 2027 | Policy prompt with JSON schema, gpt-oss-safeguard batch runs on free GPU, Haiku/nano live path with cached prompt, threshold sweep, cascade ablation (encoder-only vs two thresholds vs LLM-only), explanation plausibility against HateXplain rationales | Cascade recovers most of LLM-only accuracy at under 40% escalation; cost per 1k posts documented |
| 3. Live pipeline and queue | Mar 2027 | Jetstream consumer with normalisation and thread reconstruction, Skyware labeler on a VPS with domain, Discord bot, review queue with triage, strength knob, allow-list, appeals and audit log, decisions written back to the training store | Labels visible to subscribed accounts; queue handles a day of flagged traffic; audit log produces Article 17 fields |
| 4. Harassment layer and monitoring | Apr 2027 | Annotate 1–2k Bluesky threads with soft labels, build the (author, target) aggregator and pile-on model, evaluate on own corpus and CGA-CMV, weekly drift suite and dashboards, moderator-wellbeing features (span highlights, triage order) | Positive-class F1 and PR-AUC reported at realistic prevalence; drift report runs unattended |
| 5. Hardening and write-up | May 2027 | Adversarial robustness suite (homoglyphs, leetspeak, spacing, paraphrase), retrain with reviewer feedback, final ablations, datasheet, model card with licences, public demo and report | All six gates in one table; reproducible scripts; de-identified release |

## Phase 0: Harness and baselines (1 to 21 Dec 2026)

**Week 1 (1 to 6 Dec).** Create the repository layout from the [README](../README.md), Docker Compose, GitHub Actions and MLflow. Write download scripts and checksummed manifests for HateXplain, Davidson, Measuring Hate Speech, Civil Comments and Jigsaw Unintended Bias, DynaHate, HateCheck and the `cardiffnlp/tweet_eval` mirrors. Request ToxiGen (HF token and the Microsoft form) and the Implicit Hate Corpus survey. Write the six-head label schema module. Design the de-identified storage schema (text, timestamp, pseudonymised author). Submit the ethics review.

**Week 2 (7 to 13 Dec).** Build the evaluation harness: macro-F1, AUROC, HateCheck per-functionality accuracy, Subgroup, BPSN and BNSP AUCs with the p = -5 power mean, cross-dataset and temporal splits, and a cost and latency timer. Run `cardiffnlp/twitter-roberta-base-hate-latest`, Detoxify `unbiased` and OpenAI `omni-moderation-latest` as baselines. Log everything to MLflow.

**Week 3 (14 to 21 Dec).** Write [Moderation policy](08-moderation-policy.md) v1.0 and [Annotation guidelines](09-annotation-guidelines.md) v1. Produce the baseline table and compare it with the published numbers: the cardiffnlp card reports 0.845 on binary HateXplain and 0.925 on Davidson ([model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest)). Phase demo on 21 Dec.

- Deliverables: repo skeleton, manifests, harness, baseline table, policy v1.0, guideline v1, ethics submission.
- Owner role: research lead, with the data and annotation lead on manifests and the backend engineer on infrastructure.
- Dependencies: Hugging Face, Kaggle and Colab accounts; an OpenAI key for the free moderation endpoint.
- Exit gate checklist: baseline table within a few points of the published numbers on HateXplain and Davidson; HateCheck baseline lines for negated hate, reclaimed slurs, counter speech and neutral identity mentions; policy v1.0 merged; guideline v1 merged; MLflow runs for every baseline.
- What to cut if behind: the omni-moderation reference run (move to Phase 2); the SBIC manifest; the temporal-split code (move to Phase 1 week 3).

## Phase 1: Fast tier (Jan 2027)

**Week of 4 Jan.** Map each dataset to the heads whose definition it matches. Build the multi-head training loop starting from the cardiffnlp checkpoint; first full run on Kaggle with checkpoints every epoch, because Colab resources "are not guaranteed" ([Colab FAQ](https://research.google.com/colaboratory/faq.html)).

**Week of 11 Jan.** Add the `rationale` head on HateXplain tokens, the `target` head, and the `severity` head from Measuring Hate Speech. Add EDA augmentation first and DynaHate plus obfuscated copies second; EDA alone lifted macro-F1 from 0.773 to 0.799 at negligible compute ([target-aware augmentation](https://arxiv.org/html/2410.08053v1)).

**Week of 18 Jan.** Train the `microsoft/deberta-v3-base` challenger. Calibrate per-target thresholds. Run the first HateCheck audit and the Jigsaw subgroup audit with the AAE-vs-SAE false-positive comparison.

**Week of 25 Jan.** Export to ONNX INT8, deploy to the free CPU Basic Space ([HF pricing](https://huggingface.co/pricing)), measure p95 latency, publish the gate 1 to 3 report. Phase demo on 29 Jan.

- Deliverables: trained encoder and challenger, ONNX artefact, Space deployment, gate 1 to 3 report (FR-09 to FR-12, NFR-01, NFR-02).
- Owner role: ML engineer; backend engineer for the Space.
- Dependencies: Phase 0 harness and manifests; gated datasets approved.
- Exit gate checklist: macro-F1 at least 0.68 on 3-class HateXplain and at least 0.80 on OLID-style data with AUROC; HateCheck at least 80% overall with the four separate lines; subgroup AUCs with the p = -5 power mean and the AAE-vs-SAE comparison reported; p95 under 50 ms on CPU.
- What to cut if behind: the DeBERTa challenger (move to the Phase 5 ablation); LLM-paraphrase augmentation (keep EDA and DynaHate); the severity head (map from Measuring Hate Speech in Phase 2).

## Phase 2: Reasoner and cascade (Feb 2027)

**Week of 1 Feb.** Write the policy prompt that embeds `policy/policy.md`, the strict JSON schema and the validator. Build the provider adapters. Run `openai/gpt-oss-safeguard-20b` on free GPU; it has 21B parameters with 3.6B active and fits a 16 GB GPU, and requires the harmony format ([model card](https://huggingface.co/openai/gpt-oss-safeguard-20b)).

**Week of 8 Feb.** Batch the open reasoner over the evaluation sets. Run `claude-haiku-5-5` and `gpt-5-nano` with the identical prompt and prompt caching. Score explanation plausibility against HateXplain rationales.

**Week of 15 Feb.** Threshold sweep and the cascade ablation: encoder-only, cascade at two thresholds, LLM-only. Record cost per 1,000 posts, median and p95 latency and escalation rate.

**Week of 22 Feb.** Write up the ablation. Re-run gate 2 with the reasoner in the loop. Create the Bluesky labeler account, buy the domain, set up SSL and the VPS, and create the Discord test server and bot application, so Phase 3 starts with accounts in hand. Phase demo on 26 Feb.

- Deliverables: prompt and schema, adapters, ablation table, cost documentation (FR-13 to FR-20, NFR-04).
- Owner role: ML engineer; research lead on the ablation write-up; backend engineer on accounts.
- Dependencies: Phase 1 encoder and thresholds; API keys; free GPU time.
- Exit gate checklist: cascade recovers most of LLM-only accuracy at under 40% escalation; cost per 1,000 posts documented for all three configurations; gate 2 re-run with the reasoner; accounts for Phase 3 created.
- What to cut if behind: the `gpt-5-nano` adapter (keep Haiku); explanation plausibility (move to Phase 5); the second threshold (keep one).

## Phase 3: Live pipeline and queue (Mar 2027)

**Week of 1 Mar.** Jetstream consumer with cursor checkpoints every 30 seconds and thread reconstruction from `reply.parent` and `reply.root` ([Jetstream docs](https://bsky.network/docs/jetstream/)). Normaliser in the path. `POST /v1/moderate` end to end on SQLite.

**Week of 8 Mar.** Skyware labeler on the VPS with `warn` default label definitions; first labels visible to a subscribed test account. Discord bot in the test server with `flag`, `timeout` and `delete` behind the strict threshold.

**Week of 15 Mar.** Next.js queue: keyboard triage, span highlights, cited clause, confidence, strength knob, allow-list. Move to PostgreSQL.

**Week of 22 Mar.** Appeals route, write-back to the training store, append-only audit log with Article 17 fields, export endpoint. Run a full day of flagged traffic through the queue.

**Week of 29 Mar.** Buffer and fixes. Phase demo on 31 Mar.

- Deliverables: live consumer, labeler, bot, dashboard, audit log (FR-01 to FR-08, FR-25 to FR-32, NFR-03, NFR-05, NFR-07, NFR-08, NFR-10, NFR-11).
- Owner role: backend engineer and frontend engineer; ethics and compliance owner on the audit fields.
- Dependencies: Phase 2 accounts; ethics approval before live collection begins.
- Exit gate checklist: labels visible to subscribed accounts; one full day of flagged traffic cleared in the queue; audit export validates with every Article 17 field; appeals and write-back exercised at least once each.
- What to cut if behind: Discord `timeout` (keep `flag` and `delete`); the allow-list UI (config file only); the strength knob UI (config file only).

## Phase 4: Harassment layer and monitoring (Apr 2027)

**Week of 5 Apr.** Sample 1,000 to 2,000 reply threads from the de-identified store, stratified on flagged traffic. Set up annotation tooling, train at least three annotators on the guideline, and start annotation under exposure caps.

**Week of 12 Apr.** Build the Harassment aggregator over (author, target) pairs and reply threads: sliding-window counts, `pile_on` and `repeat_targeting` rules, and a small gradient-boosted model.

**Week of 19 Apr.** Finish annotation, compute Krippendorff's alpha, keep disagreement as soft labels. Evaluate positive-class F1 and PR-AUC on the own corpus and on ConvoKit CGA-CMV (6,842 conversations labelled by moderator removals, [ConvoKit](https://convokit.cornell.edu/documentation/awry_cmv.html)) at realistic prevalence.

**Week of 26 Apr.** Weekly drift suite over a fixed neologism and template set, the unattended weekly report, dashboards, and the moderator-wellbeing features. Phase demo on 30 Apr.

- Deliverables: own corpus with datasheet draft, aggregator, gate 5 report, drift job (FR-21 to FR-24, FR-33, FR-34, NFR-12).
- Owner role: data and annotation lead for the corpus; backend engineer for the aggregator; ML engineer for the drift suite.
- Dependencies: ethics approval; Phase 3 live store with at least four weeks of threads.
- Exit gate checklist: positive-class F1 and PR-AUC reported at realistic prevalence with confidence intervals; alpha reported; drift report has run unattended at least once; `pile_on` and `repeat_targeting` signals visible in the queue.
- What to cut if behind: the gradient-boosted model (rules only); CGA-CMV evaluation (own corpus only); dashboards (Markdown report only).

## Phase 5: Hardening and write-up (May 2027)

**Week of 3 May.** Adversarial suite: homoglyphs, leetspeak, spacing, paraphrase. Fix the canonicaliser. Attention-head ablation only if a day is spare.

**Week of 10 May.** Retrain with reviewer feedback. Final cross-dataset and temporal-slice runs. Final ablations, including the LoRA small-LLM ablation if time allows.

**Week of 17 May.** The one-command six-gate table. Datasheet, model card with licences, de-identified release packaging.

**Week of 24 May.** Report writing, public demo, and a reproducibility check by a team member who did not write the code, on a clean checkout. Final demo on 28 May.

**Week of 31 May.** Overflow only; no new work.

- Deliverables: six-gate table, report, model card, datasheet, release (FR-35, NFR-06, NFR-09).
- Owner role: research lead; ethics and compliance owner for the datasheet and model card.
- Dependencies: everything above.
- Exit gate checklist: all six gates in one table generated by one command; scripts reproduce on a clean checkout; de-identified release with checksums and licences; report submitted.
- What to cut if behind: the LoRA ablation; the attention-head ablation; the Hinglish stretch goal.

## Milestones and demo dates

| Milestone | Date |
|---|---|
| Phase 0 demo: baseline table, policy v1.0 | 21 Dec 2026 |
| Phase 1 demo: fast tier on the Space, gates 1 to 3 | 29 Jan 2027 |
| Phase 2 demo: cascade ablation and cost table | 26 Feb 2027 |
| Phase 3 demo: live labels and the queue | 31 Mar 2027 |
| Phase 4 demo: harassment signals and drift report | 30 Apr 2027 |
| Phase 5 demo: final report and release | 28 May 2027 |

## External accounts and approvals

| Dependency | Needed by | Notes |
|---|---|---|
| Hugging Face accounts and tokens; ToxiGen and Implicit Hate requests | Request by 4 Dec 2026, needed by 11 Dec | ToxiGen loads with an HF token and asks for a Microsoft form; Implicit Hate needs a short survey ([ToxiGen GitHub](https://github.com/microsoft/TOXIGEN); [implicit-hate repo](https://github.com/SALT-NLP/implicit-hate)) |
| Kaggle and Colab accounts for every team member | 4 Dec 2026 | Spread GPU quota across accounts |
| OpenAI key for `omni-moderation-latest` | 7 Dec 2026 | Free endpoint ([OpenAI pricing](https://developers.openai.com/api/docs/pricing)) |
| Ethics review | Submit by 18 Dec 2026; approved before 1 Mar 2027 | Live collection starts in Phase 3; annotation starts 5 Apr 2027 |
| Anthropic and OpenAI API keys for the live reasoner | 29 Jan 2027 | Anthropic minimum credit purchase is $5 ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)) |
| Bluesky labeler account, domain, SSL, VPS | 19 Feb 2027 | Skyware needs all three ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)) |
| Discord test server and bot application | 19 Feb 2027 | Message-content intent is self-serve below 10,000 users ([Discord docs](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review)) |

## Buffer policy

The last week of every phase is reserved for gate measurement and fixes; no new feature work starts in it. If the gate is missed at the phase demo, the phase's cut list is applied in order before the schedule moves. A slip of more than one week in any phase consumes the first week of Phase 5, which shortens the adversarial suite; Phase 5 itself cannot slip because of the course deadline. Phase 3 and Phase 5 each carry one explicit buffer week in addition. Any cut is recorded in the [Decision log](15-decision-log.md) with the date and the reason.

## Weekly cadence

- Monday, 30 minutes: stand-up. What shipped, what is blocked, API spend for the week against the $50 ceiling, and, from Phase 4 onward, the drift report that ran overnight.
- Friday, 30 minutes: gate review. Run the gate scripts on the current main branch, compare with the previous week, and record the numbers in the decision log.
- Every second Friday: risk register review, per the [Risk register](12-risk-register.md).
- Phase demo day: run the exit-gate checklist line by line with the whole team and the course supervisor present.
