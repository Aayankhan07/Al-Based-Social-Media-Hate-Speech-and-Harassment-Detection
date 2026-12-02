# AI-Based Social Media Hate Speech and Harassment Detection

**Status:** Phase 0 (harness and baselines); pipeline, API, dashboard and labeler code in place · **Started:** 2026-12-01 · **Target release:** May 2027

An explainable, human-in-the-loop moderation system that detects hate speech and harassment on social media. It runs a fast fine-tuned encoder on every post, escalates only uncertain posts to a policy-reading language model, detects pile-ons and repeat targeting across threads, and routes flagged content to a moderator review queue with span highlights, cited policy clauses, appeals and an audit log. The first deployment target is Bluesky (via the free Jetstream firehose and a labeler), with a Discord bot as the secondary target.

## Why this design

The research behind this project is in [reports/Hate speech detection project research.md](reports/Hate%20speech%20detection%20project%20research.md) and summarised in the [Literature review](docs/02-literature-review.md). The short version:

- Fine-tuned encoders beat zero-shot large language models in-domain at a small fraction of the cost, but lose 20 to 40 macro-F1 points off-distribution. Language models generalise better and can explain. A cascade uses both.
- Every published system fails on implicit hate, missing context, dialect bias, cheap obfuscation and temporal drift. Those failure modes are release gates here, not appendices.
- X charges per post read, Reddit's public API closes in March 2027 and Perspective API shuts down on 31 December 2026. Bluesky's firehose is free and lets a team act publicly through its own labeler.
- Regulators now require per-decision statements of reasons and published error rates. Appeal data shows a large share of automated removals are overturned. Label, do not delete, and keep a human in control.

## Pipeline

```
Ingestion -> Normalisation -> Fast tier -> Confidence router -> Policy reasoner
                                              |                      |
                                              v                      v
                                   Harassment aggregator -> Action and review -> Audit log and monitoring
```

| Stage | What it does | Where it lives |
|---|---|---|
| 1. Ingestion | Jetstream consumer (Bluesky) and Discord listener; keeps reply parent and root | `src/ingest/` |
| 2. Normalisation | Homoglyph and leetspeak folding, spacing repair, language id, dedupe | `src/normalise/` |
| 3. Fast tier | Multi-head encoder: `hate3`, `toxic`, `harass_type`, `target`, `severity`, `rationale`; ONNX INT8 on CPU | `src/models/` |
| 4. Confidence router | `pass`, `escalate` or `auto_label` using per-target thresholds | `src/api/` |
| 5. Policy reasoner | LLM reads the written policy plus thread context, returns strict JSON with a cited clause | `src/reasoner/` |
| 6. Harassment aggregator | `pile_on` and `repeat_targeting` signals over (author, target) pairs and threads | `src/aggregate/` |
| 7. Action and review | Bluesky `warn` / `hide` labels, Discord actions, moderator queue with appeals | `src/actions/`, `dashboard/` |
| 8. Audit log and monitoring | Append-only DSA Article 17 shaped records; weekly HateCheck, bias and drift reports | `src/api/`, `eval/` |

## Documentation

Read in this order if you are new to the project.

| # | Document | What it answers |
|---|---|---|
| 01 | [Project charter](docs/01-project-charter.md) | What are we building, for whom, by when, with what budget |
| 02 | [Literature review](docs/02-literature-review.md) | What the field knows, with citations |
| 03 | [Requirements](docs/03-requirements.md) | Functional and non-functional requirements, user stories, traceability |
| 04 | [Architecture](docs/04-architecture.md) | Stages, data contracts, storage, deployment, latency budget |
| 05 | [Data plan](docs/05-data-plan.md) | Datasets, label mapping, held-out rules, own corpus collection, versioning |
| 06 | [Model plan](docs/06-model-plan.md) | Fast tier, policy reasoner, cascade thresholds, baselines, ablations |
| 07 | [Evaluation plan](docs/07-evaluation-plan.md) | The six release gates and how to measure them |
| 08 | [Moderation policy](docs/08-moderation-policy.md) | The clause-numbered policy the reasoner cites and annotators follow |
| 09 | [Annotation guidelines](docs/09-annotation-guidelines.md) | How to label the own Bluesky thread corpus |
| 10 | [Roadmap](docs/10-roadmap.md) | Phases 0 to 5, week by week, with exit gates |
| 11 | [Ethics, privacy and compliance](docs/11-ethics-privacy-compliance.md) | Data handling, regulation, fairness, moderator wellbeing, release rules |
| 12 | [Risk register](docs/12-risk-register.md) | What can go wrong and what we do about it |
| 13 | [Glossary](docs/13-glossary.md) | Terms, metrics, datasets, models |
| 14 | [Development setup](docs/14-dev-setup.md) | Environment, running services, testing, conventions |
| 15 | [Decision log](docs/15-decision-log.md) | Why each major choice was made |

Research inputs: [reports/](reports/) holds the synthesised report; [research_notes/](research_notes/) holds the four source-linked notes it was built from.

## Release gates

Every release reports all six in one table. See the [Evaluation plan](docs/07-evaluation-plan.md).

1. In-domain: macro-F1 at least 0.68 on 3-class HateXplain, at least 0.80 on OLID-style data.
2. Functional: HateCheck at least 80 percent, with separate lines for negated hate, reclaimed slurs, counter speech and neutral identity mentions.
3. Fairness: Jigsaw Subgroup, BPSN and BNSP AUCs plus an AAE versus SAE false-positive comparison.
4. Generalisation: cross-dataset and temporal-slice macro-F1, with the drop reported.
5. Harassment: positive-class F1 and PR-AUC at realistic prevalence.
6. Systems: cost and latency per 1,000 posts for encoder-only, cascade and LLM-only, plus escalation and reviewer overturn rates.

## Timeline

| Phase | Window | Exit gate |
|---|---|---|
| 0. Harness and baselines | 1 to 21 Dec 2026 | Baseline table reproduced; policy v1 and annotation guideline v1 written |
| 1. Fast tier | Jan 2027 | In-domain, functional and fairness gates pass; p95 latency under 50 ms on CPU |
| 2. Reasoner and cascade | Feb 2027 | Cascade recovers most LLM-only accuracy at under 40 percent escalation; cost per 1k posts documented |
| 3. Live pipeline and queue | Mar 2027 | Labels visible on Bluesky; queue handles a day of flagged traffic; audit log produces Article 17 fields |
| 4. Harassment layer and monitoring | Apr 2027 | Positive-class F1 and PR-AUC reported; drift report runs unattended |
| 5. Hardening and write-up | May 2027 | All six gates in one table; reproducible scripts; de-identified release |

## Planned repository layout

```
README.md
docs/                  this documentation set
data/                  raw/ interim/ processed/  (git-ignored except manifests)
policy/policy.md       versioned moderation policy used as the reasoner prompt
src/ingest/            Jetstream consumer, Discord listener
src/normalise/         canonicalisation, language id, dedupe
src/models/            fast-tier training, export, inference
src/reasoner/          policy prompt, JSON schema, provider adapters
src/aggregate/         harassment aggregator
src/actions/           Skyware labeler client, Discord actions
src/api/               FastAPI service
dashboard/             Next.js review queue
eval/                  harness, gates, HateCheck, bias, drift and adversarial suites
scripts/               dataset download, annotation tooling
tests/
```

## Stack

Python 3.11+, PyTorch, Hugging Face `transformers` / `datasets` / `evaluate`, ONNX Runtime (INT8), FastAPI, PostgreSQL (SQLite locally), Next.js (App Router, TypeScript), Skyware (Bluesky labeler), discord.py, Docker Compose, GitHub Actions, MLflow. Hosting: Hugging Face Space (free CPU) for the demo, Colab or Kaggle for training, a small VPS for the labeler and API.

## Getting started

Follow the [Development setup](docs/14-dev-setup.md). Phase 0 work begins with the dataset loaders and the evaluation harness described in the [Data plan](docs/05-data-plan.md) and [Evaluation plan](docs/07-evaluation-plan.md).

## Content warning

This project handles hateful and abusive text by design. Annotation sessions are capped, examples in the docs use placeholders instead of real slurs, and the [Ethics, privacy and compliance](docs/11-ethics-privacy-compliance.md) document sets the wellbeing rules for everyone who reviews content.
