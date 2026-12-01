# Requirements specification

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This document lists what the system must do and how well, in testable form, so that engineers can build against it, the research lead can map it to the six evaluation gates, and assessors can check what was promised. It is organised by the eight pipeline stages fixed in the [Architecture](04-architecture.md). Rationale lives in the [Project charter](01-project-charter.md) and the [Literature review](02-literature-review.md); test procedures live in the [Evaluation plan](07-evaluation-plan.md).

## User stories

- As a volunteer moderator, I want to triage flagged posts from the keyboard, see the highlighted span and the cited policy clause, and confirm or overturn in one keystroke, so that I clear a day's queue without reading more abuse than necessary. Structured span-level explanations made professional moderators 7.4% faster and were preferred by 84% ([Calabrese et al.](https://arxiv.org/html/2406.04106)).
- As a Discord server admin, I want to set a strict threshold and a keyword allow-list for my server, and have the bot only `timeout` or `delete` above that threshold, so that I keep final control the way the moderator literature says matters most ([Facebook groups study](https://arxiv.org/pdf/2610.05470)).
- As a Bluesky end user, I want to subscribe to the labeler and get `warn` by default, opt in to `hide` if I prefer, and appeal a label on my own post, so that moderation is something I choose rather than something done to me.
- As a researcher, I want to rerun every experiment from manifests, seeds and MLflow runs, swap the reasoner provider by configuration, and read the cascade cost-accuracy ablation, so that I can build on the results.
- As a course assessor, I want one command that regenerates the six-gate table and a README that explains every number, so that I can verify the claims without the team present.

## Functional requirements

Each requirement is testable; the acceptance criterion (AC) is the test.

### Stage 1: Ingestion

| ID | Requirement | AC |
|---|---|---|
| FR-01 | The Jetstream consumer subscribes to `app.bsky.feed.post`, keys records on their `at://` URI and persists its cursor at least every 30 seconds. | Kill and restart the consumer; it resumes from the saved cursor and no post receives two decision records, because Jetstream delivers at least once ([Jetstream docs](https://bsky.network/docs/jetstream/)). |
| FR-02 | Every ingested post retains `reply.parent` and `reply.root` references. | A sample of 1,000 replies reconstructs its thread without extra API calls. |
| FR-03 | The consumer logs any cursor gap with its range and raises an alert, since the replay window is undocumented. | Simulate a 10-minute outage; the gap appears in the log and the alert channel. |
| FR-04 | The discord.py listener receives message-create events only in configured guilds. | A message in a configured guild enters the pipeline within 2 seconds; one in an unconfigured guild never does. |

### Stage 2: Normalisation

| ID | Requirement | AC |
|---|---|---|
| FR-05 | The canonicaliser folds homoglyphs, reverses leetspeak and repairs spacing before any model sees the text. | On the adversarial suite, the homoglyph flip rate is reported and is lower than the unnormalised rate; a published canonicaliser reduced homoglyph flips to zero ([Baszta](https://arxiv.org/pdf/2609.29266)). |
| FR-06 | Language identification tags every item; non-English items are logged and skipped. | A mixed sample shows no non-English item reaching the fast tier. |
| FR-07 | Exact and near-duplicate texts within a 24-hour window are scored once. | Re-posting an identical text produces one decision record linked to both URIs. |
| FR-08 | Handles are stripped and authors pseudonymised before any write to storage. | A database scan finds no raw handle or DID in text or author columns. |

### Stage 3: Fast tier

| ID | Requirement | AC |
|---|---|---|
| FR-09 | The encoder returns all six heads: `hate3`, `toxic`, `harass_type`, `target`, `severity`, `rationale`. | Every response validates against the published JSON schema. |
| FR-10 | The model is served from an ONNX INT8 export behind FastAPI. | `POST /v1/score` returns from the ONNX artefact; the PyTorch checkpoint is not loaded at serve time. |
| FR-11 | Every score carries the model version and dataset manifest hash. | Fields are present and match the MLflow run. |
| FR-12 | A batch endpoint scores files of up to 10,000 texts for evaluation. | HateCheck's 3,728 cases ([HF card](https://huggingface.co/datasets/Paul/hatecheck)) score in one call. |

### Stage 4: Confidence router

| ID | Requirement | AC |
|---|---|---|
| FR-13 | The router assigns `pass`, `escalate` or `auto_label` using per-target thresholds read from a versioned configuration file. | Changing a threshold needs no retraining and is reflected on the next request. |
| FR-14 | The Low/High strength knob maps to two named threshold pairs, following the Reddit pattern of Low being most accurate ([The Register](https://www.theregister.com/2024/03/07/reddit_introduces_aipowered_harassment_filter/)). | Switching the knob changes the escalation rate in the next hourly metric. |
| FR-15 | Texts matching the keyword allow-list bypass auto-labelling but are still logged. | An allow-listed term never produces an `auto_label` decision. |
| FR-16 | The escalation rate is computed hourly and daily. | The metric is visible in the dashboard and the weekly report. |

### Stage 5: Policy reasoner

| ID | Requirement | AC |
|---|---|---|
| FR-17 | The reasoner receives the versioned policy text, the post, its parent and a thread summary, and returns strict JSON with `violation`, `category`, `target`, `severity`, `policy_clause`, `rationale` and `confidence`. | 100% of outputs validate; an invalid output is retried once, then routed to the review queue. |
| FR-18 | Provider adapters exist for `openai/gpt-oss-safeguard-20b` (batch), `claude-haiku-5-5` and `gpt-5-nano` with the identical prompt. | Switching provider is a configuration change; the prompt hash is identical across providers. |
| FR-19 | `policy_clause` must be a clause ID that exists in the cited policy version. | An unknown clause fails validation and is queued. |
| FR-20 | The policy prompt is cached where the provider supports it. | Cache hit ratio is logged; Haiku 5.5 cache hits cost a tenth of input price ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)). |

### Stage 6: Harassment aggregator

| ID | Requirement | AC |
|---|---|---|
| FR-21 | The aggregator maintains sliding-window counts over (author, target) pairs and reply threads. | Counts match a replayed fixture exactly. |
| FR-22 | `pile_on` fires when at least N distinct flagged authors reply to one target within window W; N and W are configurable. | A fixture thread with N attackers fires; one with N-1 does not. |
| FR-23 | `repeat_targeting` fires when one author is flagged against the same target on at least D distinct days. | A fixture with D days fires; D-1 does not. |
| FR-24 | Aggregator signals never auto-label in v1; they open a queue item with the thread view. | No label is emitted with an aggregator signal as sole ground. |

### Stage 7: Action and review

| ID | Requirement | AC |
|---|---|---|
| FR-25 | The Skyware labeler publishes label definitions with `defaultSetting` `warn`; `hide` is available only as a user override, per the atproto moderation model ([atproto docs](https://raw.githubusercontent.com/bluesky-social/atproto/main/packages/api/docs/moderation.md)). | The service record shows `warn` defaults; no `!takedown` value is ever emitted. |
| FR-26 | A reviewer overturn emits a negation label for the same URI. | The label disappears in the official client within its 6-hour service-record cache ([atproto docs](https://raw.githubusercontent.com/bluesky-social/atproto/main/packages/api/docs/moderation.md)). |
| FR-27 | The Discord bot always `flag`s; it issues `timeout` or `delete` only above the server's strict threshold. | Below threshold, only a mod-log message appears. |
| FR-28 | Every queue action is reachable from the keyboard. | A reviewer clears a 50-item fixture without the mouse. |
| FR-29 | Every escalated item shows the rationale span, the cited clause and the confidence score. | A UI test finds all three elements on each escalated card. |
| FR-30 | Users can appeal a label; appeals enter the queue with priority and record an outcome. | An appeal moves to the top of the queue and its outcome is logged. |
| FR-31 | Reviewer decisions are written back to the training store with a pseudonymised reviewer ID and timestamp. | The next dataset manifest includes the new rows. |

### Stage 8: Audit log and monitoring

| ID | Requirement | AC |
|---|---|---|
| FR-32 | One append-only audit record per decision carries the DSA Article 17 fields: decision, ground (policy clause), whether automated, redress path, timestamps, model version, policy version and pseudonymised content reference ([European Commission](https://digital-strategy.ec.europa.eu/en/policies/dsa-brings-transparency)). | The table has no UPDATE or DELETE grants; an export of one day validates against the schema. |
| FR-33 | A weekly report publishes per-functionality HateCheck accuracy, subgroup AUCs, escalation rate, overturn rate and cost per 1,000 posts. | The report runs unattended for four consecutive weeks. |
| FR-34 | A drift suite re-scores a fixed neologism and template set weekly and alerts when the label-flip rate exceeds a configured threshold. | Injecting a flipped fixture raises the alert. |
| FR-35 | One command regenerates the six-gate table from manifests and MLflow runs. | The command succeeds on a clean checkout with free hardware. |

## Non-functional requirements

| ID | Area | Requirement |
|---|---|---|
| NFR-01 | Latency | Fast tier p95 under 50 ms per post on the free CPU Basic Space; encoders run at about 24 ms per request on CPU ([distillation recipe](https://arxiv.org/abs/2608.21570)). |
| NFR-02 | Throughput | The fast tier sustains at least 10 posts per second on 2 vCPU, well above the 1.2 per second that 100,000 posts a day requires. |
| NFR-03 | Availability | The labeler endpoint answers 99% of health checks measured weekly; outages are logged with duration. |
| NFR-04 | Cost | LLM API spend stays under $50 for the project; any day above $2 alerts; cost per 1,000 posts is documented for each configuration (gate 6). |
| NFR-05 | Privacy | Storage keeps text and timestamps only; handles are stripped, IDs pseudonymised with a destruction schedule, and raw text with identifiers is never redistributed ([PETLP](https://arxiv.org/html/2508.09232v1); [DLT-Corpus](https://arxiv.org/pdf/2602.22045)). |
| NFR-06 | Fairness | Gate 3 is met: Subgroup, BPSN and BNSP AUCs over the 24 identity columns with the p = -5 power mean ([bias_auc implementation](https://huggingface.co/spaces/Intel/bias_auc/blob/main/bias_auc.py)) plus the AAE-vs-SAE false-positive comparison. |
| NFR-07 | Explainability | Every escalated decision shows a span highlight and a cited clause; free-text rationale is one sentence and never shown without the clause. |
| NFR-08 | Auditability | Every decision has an Article 17-shaped record (FR-32); the log is append-only. |
| NFR-09 | Reproducibility | Seeds, dataset manifests with checksums and MLflow runs exist for every reported number. |
| NFR-10 | Security | Secrets in environment variables; dashboard behind authentication; calibrated scores never exposed to end users, since model stealing makes evasion 13 to 21 times faster ([HateBench](https://arxiv.org/html/2501.16750)). |
| NFR-11 | Accessibility | The dashboard is fully keyboard-operable, every control has a visible label and screen-reader name, and highlighted spans do not rely on colour alone. |
| NFR-12 | Moderator wellbeing | Triage order, span highlighting and a content-softening toggle are on by default; the queue shows a session timer. |

## Data requirements

- Training sets: HateXplain, Davidson 2017, Measuring Hate Speech, Civil Comments / Jigsaw Unintended Bias, DynaHate, ToxiGen (gated), Implicit Hate Corpus (survey) and SBIC, each mapped only to the heads whose definition it matches, as set out in the [Data plan](05-data-plan.md).
- Test-only: HateCheck, never in any training manifest.
- Thread-level: ConvoKit CGA-CMV and the Qian et al. Reddit and Gab sets.
- Own corpus: 1,000 to 2,000 de-identified Bluesky reply threads, at least three annotators, soft labels, agreement and aggregate annotator attitudes reported in the datasheet.
- Every dataset has a manifest with checksums, licence and split definition; tweet-ID-only sets are not used.

## Interface requirements

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/score` | Fast-tier heads for one or more texts |
| POST | `/v1/score/batch` | File-based scoring for evaluation |
| POST | `/v1/moderate` | Full cascade: score, route, reason if escalated, return decision |
| GET | `/v1/decisions/{id}` | Decision with its audit record |
| GET | `/v1/queue` | Review items filtered by band, severity, target, platform |
| POST | `/v1/queue/{id}/decision` | Reviewer confirm, overturn or escalate; triggers write-back |
| POST | `/v1/appeals` | Submit an appeal for a labelled URI |
| GET | `/v1/appeals/{id}` | Appeal status and outcome |
| GET | `/v1/signals` | `pile_on` and `repeat_targeting` signals for a target or thread |
| GET | `/v1/policy` | Current policy text and version; `/v1/policy/versions` lists history |
| GET, PUT | `/v1/settings` | Strength knob, allow-list, strict threshold per deployment |
| GET | `/v1/metrics` | Escalation rate, overturn rate, latency, cost |
| GET | `/v1/drift/latest` | Most recent drift report |
| GET | `/v1/audit/export` | Article 17 records for a date range |
| GET | `/v1/health` | Liveness and model version |

### Labeler label values

Label values are at most 128 bytes and are signed by the labeler ([AT Protocol label spec](https://atproto.com/specs/label)). The labeler publishes `hate-speech`, `harassment`, `pile-on` and `repeat-targeting`, each with `defaultSetting` `warn` and `blurs` `content`; subscribers may set any of them to `hide` or `ignore`. Overturns emit the same value with `neg` set. The system never emits `!takedown` or `!suspend`.

### Discord actions

`flag` posts the clause, severity and confidence to the mod-log channel and is always permitted; `timeout` and `delete` are issued only above the strict threshold and are always logged with the audit record.

## Constraints and dependencies

Python 3.11 or newer, PyTorch, Hugging Face `transformers`, `datasets` and `evaluate`, ONNX Runtime, FastAPI, PostgreSQL (SQLite locally), Next.js App Router with TypeScript, Skyware, discord.py, Docker Compose, GitHub Actions and MLflow, as fixed in [Dev setup](14-dev-setup.md). External dependencies: Jetstream public endpoints; a Bluesky account, domain and SSL for Skyware ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)); Discord message-content intent, self-serve below 10,000 users ([Discord docs](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review)); Hugging Face tokens for gated sets; hosted LLM API keys; ethics approval before own-corpus annotation.

## Traceability

| Requirements | Phase | Gate |
|---|---|---|
| FR-09 to FR-12, NFR-01, NFR-02 | Phase 1 | 1, 2, 3, 6 |
| FR-13 to FR-20, NFR-04 | Phase 2 | 6 (cascade ablation), 2 |
| FR-01 to FR-08, FR-25 to FR-32, NFR-03, NFR-05, NFR-07, NFR-08, NFR-10, NFR-11 | Phase 3 | 6 |
| FR-21 to FR-24, FR-33, FR-34, NFR-12 | Phase 4 | 5, 2 (drift lines) |
| FR-35, NFR-06, NFR-09 | Phase 5 | 1 to 6 (single table), 4 |
