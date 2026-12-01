# System architecture

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This document describes how the moderation service is put together: the eight pipeline stages, the records that flow between them, where each component runs, and how each stage fails without corrupting the audit trail. It is written for engineers implementing or reviewing any stage and for researchers who need to know which component produces a number reported in the [Evaluation plan](07-evaluation-plan.md). Design rationale is in the [Decision log](15-decision-log.md); model internals are in the [Model plan](06-model-plan.md); data handling rules are in the [Data plan](05-data-plan.md) and [Ethics, privacy and compliance](11-ethics-privacy-compliance.md).

## Context diagram

```mermaid
flowchart LR
  subgraph ext[External systems]
    JS[Bluesky Jetstream firehose]
    DG[Discord gateway]
    LLM[Policy reasoner providers<br/>gpt-oss-safeguard-20b, claude-haiku-5-5, gpt-5-nano]
    BSKY[Bluesky app views<br/>accounts subscribed to our labeler]
    DSV[Discord servers we administer]
  end
  subgraph sys[Hate and harassment moderation service]
    PIPE[Pipeline stages 1 to 6]
    API[FastAPI service]
    LAB[Skyware labeler]
    BOT[discord.py bot]
    DASH[Next.js review queue]
    DB[(PostgreSQL)]
  end
  MOD[Moderators, reviewers, appellants]
  JS --> PIPE
  DG --> PIPE
  PIPE <--> LLM
  PIPE --> DB
  API <--> DB
  DASH --> API
  MOD --> DASH
  API --> LAB --> BSKY
  API --> BOT --> DSV
```

## Pipeline diagram

```mermaid
flowchart TD
  S1[1. Ingestion] --> S2[2. Normalisation] --> S3[3. Fast tier] --> S4{4. Confidence router}
  S4 -- pass --> M[scores table only]
  S4 -- escalate --> S5[5. Policy reasoner]
  S4 -- auto_label --> S6
  S5 --> S6[6. Harassment aggregator]
  S6 --> S7[7. Action and review]
  S7 --> S8[8. Audit log and monitoring]
  S7 -. reviewer write-back .-> TS[(Training store)]
  S5 -. timeout or invalid JSON .-> FB[fallback: fast-tier decision, queued for review]
  FB --> S7
```

## Stages

### 1. Ingestion

- **Responsibility.** Subscribe to the Bluesky firehose and a Discord gateway, keep only post-like events, and persist one post record per event with its reply references so threads can be rebuilt later without API calls.
- **Inputs.** Jetstream WebSocket at `wss://jetstream.us-west.bsky.network` or `wss://jetstream.us-east.bsky.network`, filtered with `wantedCollections=app.bsky.feed.post`; no authentication is needed for the live tail, filters accept up to 100 collections and 10,000 DIDs, and `?cursor=N` resumes with at-least-once delivery keyed on the `at://` URI ([Jetstream docs](https://bsky.network/docs/jetstream/)). Discord message events from the bot's Message Content intent, which is self-serve below 10,000 users ([Discord docs](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review)).
- **Outputs.** Post records (contract below) in `posts`, plus an `ingest_cursors` row.
- **Component.** `src/ingest/jetstream_consumer.py`, `src/ingest/discord_listener.py`.
- **Failure handling.** The consumer checkpoints the Jetstream cursor to the database every five seconds and on shutdown. On reconnect it resumes from the checkpoint minus a 30-second overlap and de-duplicates by `at://` URI, because delivery is at-least-once. The replay window is bounded but its length is undocumented ([Jetstream docs](https://bsky.network/docs/jetstream/)), so if the server rejects the cursor the consumer writes an `ingest_gaps` row with the missing interval, resumes from live, and raises a gap metric; gaps are tolerated, never silently skipped. Bandwidth is manageable: a posts-only zstd stream is about 850 MB per day and one Jetstream instance served twelve consumers from a $5 per month VPS ([jazco.dev](https://jazco.dev/2024/09/24/jetstream/)). The Discord listener relies on the library's reconnect logic and records the last processed message id per channel.

### 2. Normalisation

- **Responsibility.** Produce a canonical text for scoring while keeping the raw text for reviewers and the reasoner. Steps: Unicode NFKC, homoglyph folding to the nearest ASCII letter, leetspeak reversal, zero-width removal and spacing repair, handle replacement with `@user`, URL replacement with `<url>`, language identification, and de-duplication by normalised-text hash within 24 hours. An inference-time canonicaliser of this kind reduced the homoglyph flip rate to zero and the overall flip rate from 8.7% to 3.0% in one study ([Baszta](https://arxiv.org/pdf/2609.29266)).
- **Inputs.** Post records. **Outputs.** `text_norm`, `lang`, `norm_ops`, `is_duplicate` on the same record.
- **Component.** `src/normalise/`.
- **Failure handling.** All transforms are pure functions with property tests (idempotence, length bounds). Posts whose language cannot be identified are marked `lang: "und"` and scored as English; posts identified as non-English are counted but not scored in v1, since non-English text is a v1 non-goal.

### 3. Fast tier

- **Responsibility.** Score every English post with the multi-head encoder (heads `hate3`, `toxic`, `harass_type`, `target`, `severity`, `rationale`) exported to ONNX INT8.
- **Inputs.** `text_norm`. **Outputs.** Fast-tier score record in `scores`.
- **Component.** `src/models/infer.py`, loaded by `src/api/` and by the Hugging Face Space demo.
- **Failure handling.** The model version is checked at start-up against the registry and the service refuses to start if the ONNX session cannot load (fail closed). Requests are batched up to 32 with a 200 ms batching window; a per-request timeout of 500 ms returns an error that the router treats as `escalate` so that nothing is silently passed.

### 4. Confidence router

- **Responsibility.** Turn a score record into a band using per-target thresholds. The routing score is the maximum of `hate3.hate`, `toxic`, and the `harass_type` probabilities; the threshold row is selected by the top `target` prediction. Bands: `pass` below the low threshold, `escalate` between thresholds, `auto_label` at or above the high threshold. A separate strict threshold gates Discord `timeout` and `delete`.
- **Inputs.** Score record, threshold config. **Outputs.** Router decision record in `decisions`.
- **Component.** `src/api/router.py`.
- **Failure handling.** A target without its own threshold row falls back to the `other` row. If the reasoner times out or returns invalid JSON twice, the router applies the fast-tier decision in fallback mode: the item is queued for human review with no label emitted and `reasoner_status: "fallback"` recorded, so reasoner outages degrade to slower review rather than to unexplained labels.

### 5. Policy reasoner

- **Responsibility.** Re-judge the `escalate` band against the written policy. The provider receives `policy/policy.md` as a cached system prompt plus the raw and normalised post, parent and root texts, a thread summary, and the fast-tier target hint, and returns strict JSON (contract below).
- **Inputs.** Router decisions in the `escalate` band. **Outputs.** Reasoner output plus an envelope (provider, model, policy version, token counts, latency, attempts).
- **Component.** `src/reasoner/` with one adapter per provider behind a single `judge()` interface; the active adapter is chosen by `REASONER_PROVIDER`. Swapping providers is a configuration change because the prompt is identical.
- **Failure handling.** Timeout 8 s, two retries with exponential backoff, JSON schema validation, one repair prompt on invalid output, then fallback (stage 4). A daily cost cap and a circuit breaker stop the adapter after repeated 429 or 5xx responses. The Groq preview of `openai/gpt-oss-safeguard-20b` is limited to 3 requests per minute and 1,000 per day on the Developer plan ([Groq rate limits](https://console.groq.com/docs/rate-limits)), so that adapter is batch-only.

### 6. Harassment aggregator

- **Responsibility.** Compute `pile_on` (many distinct flagged authors replying to one target inside a time window) and `repeat_targeting` (one author flagged against the same target across multiple days) over (author, target) pairs and reply threads.
- **Inputs.** Flagged decisions, post reply references, pseudonymised author and target ids. **Outputs.** Aggregator signal records that create or re-prioritise queue items.
- **Component.** `src/aggregate/`, run as a job every five minutes.
- **Failure handling.** Signals are idempotent on (signal type, target, window start); the job recomputes the two most recent windows on each run so late-arriving posts are included. Signal thresholds are versioned (`rule_version`).

### 7. Action and review

- **Responsibility.** Emit Bluesky labels through the Skyware labeler (`warn` by default, `hide` as user opt-in) and Discord `timeout` or `delete` only above the strict threshold; present the review queue with keyboard triage, span highlights, the cited policy clause, confidence, a Low/High strength knob, a keyword allow-list, and an appeals route; write reviewer decisions back to the training store. Labels follow the AT Protocol label record (`src`, `uri`, `cid`, `val`, `neg`, `cts`, `exp`, `sig`) and are reversible by emitting the same label with `neg: true` ([AT Protocol label spec](https://atproto.com/specs/label)); the labeler's service record declares `defaultSetting`, `severity` and `blurs` per label and users override per label with hide, warn or ignore ([atproto moderation docs](https://raw.githubusercontent.com/bluesky-social/atproto/main/packages/api/docs/moderation.md)).
- **Inputs.** Router decisions, reasoner outputs, aggregator signals, reviewer actions. **Outputs.** Emitted labels, Discord actions, review decisions, training-store rows.
- **Component.** `src/actions/` (Skyware client, Discord actions), `dashboard/`.
- **Failure handling.** Label emission is idempotent on (uri, cid, val). If the labeler is unreachable, actions wait in `pending_actions` and retry with backoff; nothing is lost. The official client caches labeler service definitions for six hours ([atproto moderation docs](https://raw.githubusercontent.com/bluesky-social/atproto/main/packages/api/docs/moderation.md)), so label definition changes are planned, not hot-fixed. Never delete on Bluesky.

### 8. Audit log and monitoring

- **Responsibility.** Append one record per decision (any router outcome other than `pass`, every reviewer and appeal outcome) shaped after the EU Digital Services Act Article 17 statement of reasons, which must explain each decision including whether automated means were used ([European Commission](https://digital-strategy.ec.europa.eu/en/policies/dsa-brings-transparency)); emit metrics; produce the weekly reports listed under Observability.
- **Component.** `src/api/audit.py`, `eval/` for the weekly suites.
- **Failure handling.** The database role used by the API has INSERT but not UPDATE or DELETE on `audit_log`; each record carries the hash of the previous record so tampering is detectable. Reversals are new records that reference the original.

## Data contracts

Post record (`posts`). The `at://` URI is needed to emit a label, so the operational store keeps it; everything exported or used for training uses `author_pseudonym` (HMAC of the DID with a server-side key).

```json
{
  "post_id": "at://did:plc:example/app.bsky.feed.post/3kxyz",
  "cid": "bafyreiexample",
  "platform": "bluesky",
  "author_pseudonym": "a_9f2c41",
  "text_raw": "original text with @handle and link",
  "text_norm": "original text with @user and <url>",
  "lang": "en",
  "created_at": "2026-12-01T10:15:30Z",
  "ingested_at": "2026-12-01T10:15:31Z",
  "reply_parent": "at://did:plc:other/app.bsky.feed.post/3kxya",
  "reply_root": "at://did:plc:other/app.bsky.feed.post/3kxq1",
  "norm_ops": ["nfkc", "homoglyph_fold", "handle_strip", "url_strip"],
  "is_duplicate": false,
  "jetstream_cursor": 1764583530000000
}
```

Fast-tier score record (`scores`). Rationale spans are character offsets into `text_norm`.

```json
{
  "post_id": "at://did:plc:example/app.bsky.feed.post/3kxyz",
  "model_version": "fast-tier-2027.01.3+onnx-int8-4f1e",
  "hate3": {"hate": 0.71, "offensive": 0.22, "normal": 0.07},
  "toxic": 0.83,
  "harass_type": {"insult": 0.64, "threat": 0.05, "identity_attack": 0.69, "sexual_harassment": 0.02},
  "target": {"religion": 0.81, "nationality_origin": 0.12, "none": 0.03},
  "severity": {"0": 0.05, "1": 0.20, "2": 0.55, "3": 0.20},
  "rationale_spans": [[14, 27], [41, 52]],
  "latency_ms": 18.4
}
```

Router decision (`decisions`).

```json
{
  "decision_id": "d_01HX7",
  "post_id": "at://did:plc:example/app.bsky.feed.post/3kxyz",
  "routing_score": 0.71,
  "routing_head": "hate3.hate",
  "predicted_target": "religion",
  "thresholds": {"low": 0.30, "high": 0.92, "strict": 0.97, "config_version": "thr-2027.02.1"},
  "band": "escalate",
  "reasoner_status": "requested"
}
```

Policy reasoner output. These seven fields are the complete contract; the envelope is stored beside it.

```json
{
  "violation": true,
  "category": "hate",
  "target": ["religion"],
  "severity": 2,
  "policy_clause": "H4",
  "rationale": "The post attributes a dehumanising trait to [group] as a whole rather than criticising a belief.",
  "confidence": 0.84
}
```

Aggregator signal (`aggregator_signals`).

```json
{
  "signal_id": "pile_on:t_4d7a:2026-12-01T06:00Z",
  "signal": "pile_on",
  "target_pseudonym": "t_4d7a",
  "author_pseudonym": null,
  "thread_root": "at://did:plc:other/app.bsky.feed.post/3kxq1",
  "window_start": "2026-12-01T06:00:00Z",
  "window_end": "2026-12-01T12:00:00Z",
  "distinct_flagged_authors": 9,
  "flagged_posts": 14,
  "days_active": 1,
  "score": 0.88,
  "rule_version": "agg-2027.04.1",
  "contributing_decisions": ["d_01HX7", "d_01HX9"]
}
```

For `repeat_targeting` the record carries `author_pseudonym`, `days_active` above one, and `flagged_posts` counted across days.

Review decision (`review_decisions`).

```json
{
  "review_id": "r_0042",
  "queue_item_id": "q_0917",
  "decision_id": "d_01HX7",
  "reviewer_pseudonym": "m_02",
  "system_decision": {"action": "warn", "category": "hate", "policy_clause": "H4", "confidence": 0.84},
  "reviewer_decision": {"action": "none", "category": "offensive", "target": ["religion"], "severity": 1, "policy_clause": "O4"},
  "outcome": "overturned",
  "strength_setting": "low",
  "allow_list_hit": false,
  "is_appeal": false,
  "note": "Quotes the slur to denounce it; counter speech.",
  "write_back": {"training_store_id": "ts_5531", "soft_label_hate3": {"hate": 0.0, "offensive": 1.0, "normal": 0.0}}
}
```

Audit record (`audit_log`). `content_ref` is the HMAC pseudonym of the post URI.

```json
{
  "audit_id": "au_000913",
  "decision_id": "d_01HX7",
  "content_ref": "c_8b1e77",
  "platform": "bluesky",
  "decision": "label_warn",
  "ground": {"basis": "terms", "policy_clause": "H4", "policy_version": "policy-1.2.0"},
  "automated": true,
  "decided_by": "policy_reasoner",
  "automation_detail": {"fast_tier_band": "escalate", "reasoner_provider": "anthropic", "reasoner_model": "claude-haiku-5-5", "confidence": 0.84},
  "redress": {"path": "appeal", "url": "https://dashboard.example/appeal/d_01HX7", "window_days": 30},
  "timestamps": {"content_created": "2026-12-01T10:15:30Z", "decided": "2026-12-01T10:15:33Z", "actioned": "2026-12-01T10:15:34Z", "reversed": null},
  "model_version": "fast-tier-2027.01.3+onnx-int8-4f1e",
  "threshold_config_version": "thr-2027.02.1",
  "previous_record_hash": "sha256:1c9e"
}
```

## Storage design

PostgreSQL in deployment, SQLite with the same schema for local development.

| Table | Holds | Pseudonymised? |
|---|---|---|
| `posts` | Post records, reply references, cursor | Real URI and CID kept for action and negation; purged 90 days after the last decision unless an appeal is open; author stored only as pseudonym |
| `scores` | Fast-tier score records, one per model version | Keyed by post id |
| `decisions` | Router decisions and reasoner envelopes | Keyed by post id |
| `reasoner_outputs` | The seven-field JSON plus provider envelope | Keyed by decision id |
| `aggregator_signals` | Pile-on and repeat-targeting signals | Author and target pseudonyms only |
| `queue_items`, `review_decisions` | Review queue state and reviewer outcomes | Reviewer pseudonym |
| `audit_log` | Append-only Article 17-shaped records | `content_ref` pseudonym only; safe to export |
| `training_store` | Text, soft labels, provenance (reviewer, annotator, dataset manifest) | No URI, no DID; text has handles stripped; timestamps kept |
| `model_registry`, `policy_versions`, `threshold_configs` | Version metadata referenced by every audit record | Not personal |
| `ingest_cursors`, `ingest_gaps`, `pending_actions` | Operational state | Not personal |

Recommended practice for social-media research corpora is to keep text and timestamps, strip handles and pseudonymise ids ([DLT-Corpus](https://arxiv.org/pdf/2602.22045); [PETLP](https://arxiv.org/html/2508.09232v1)); the training store follows that rule exactly.

## Deployment topology

| Environment | Runs | Sizing |
|---|---|---|
| Hugging Face Space, CPU Basic | Fast-tier demo: FastAPI plus a small UI, ONNX INT8 model, no database, no labels, rate-limited | 2 vCPU, 16 GB, free ([HF pricing](https://huggingface.co/pricing)) |
| VPS, roughly $5 per month | Docker Compose: `api`, `dashboard` (Next.js), `labeler` (Skyware), `bot`, `aggregator`, `postgres`, `caddy` for TLS | Reference sizing is Ozone's: public IPv4 and DNS, ports 80 and 443, 2 or more GB RAM, 2 or more cores, 40 or more GB SSD ([Ozone HOSTING.md](https://raw.githubusercontent.com/bluesky-social/ozone/main/HOSTING.md)); Skyware is lighter and needs only a Bluesky account, a domain and SSL ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)) |
| Local | Docker Compose with `postgres`, `api`, `dashboard`; SQLite fallback with `DATABASE_URL=sqlite:///dev.db` | Developer laptop |
| Google Colab or Kaggle | Fast-tier training, ONNX export, `openai/gpt-oss-safeguard-20b` batch runs (fits a 16 GB GPU ([HF model card](https://huggingface.co/openai/gpt-oss-safeguard-20b))) | Free GPU sessions |

The dashboard runs on the VPS behind Caddy because the queue needs authenticated database access; the notes mention Vercel's hobby tier as a free alternative if the VPS is constrained.

## Latency and throughput budget

Targets are per post; the Phase 1 exit gate requires fast-tier p95 under 50 ms on CPU.

| Stage | Budget | Evidence |
|---|---|---|
| 1. Ingestion | Under 1 s from firehose event to `posts` row | Posts-only stream about 850 MB per day ([jazco.dev](https://jazco.dev/2024/09/24/jetstream/)) |
| 2. Normalisation | Under 1 ms | Pure string operations |
| 3. Fast tier | p50 under 25 ms, p95 under 50 ms | About 24 ms per request for a CPU encoder ([arXiv 2608.21570](https://arxiv.org/abs/2608.21570)); ONNX Runtime INT8 DistilBERT 2.76 ms per sample at sequence length 32 ([arXiv 2211.07715](https://arxiv.org/pdf/2211.07715)); INT8 gains of 2.9x for BERT-12 and 3.3x for DistilBERT with VNNI ([Microsoft](https://opensource.microsoft.com/blog/2021/03/01/optimizing-bert-model-for-intel-cpu-cores-using-onnx-runtime-default-execution-provider/)); 11.1 ms per sample for INT8 on CPU at batch 8 in a student benchmark ([hps.vi4io.org](https://hps.vi4io.org/_media/teaching/summer_term_2025/stud/scap/saad_ahmad.pdf)) |
| 4. Confidence router | Under 1 ms | Table lookup |
| 5. Policy reasoner | p50 about 1 s, timeout 8 s, asynchronous | GPT-4 class judges at about 1.1 s ([GOSU.ai study](https://arxiv.org/abs/2510.17924)); hosted models between 844 ms and 1,426 ms median ([To Jev or Not](https://arxiv.org/html/2610.03324)) |
| 6. Harassment aggregator | Five-minute job | Batch over the database |
| 7. Action and review | Label within 10 s of decision | Retry queue |
| 8. Audit log | Same transaction as the decision | Append-only insert |

Throughput: the notes estimate that one vCPU at 24 ms per request sustains about 41 requests per second, or roughly 3.6M posts per day, so 100,000 posts per day (about 1.2 per second) fits the free Space with INT8 headroom for spikes.

## Configuration and versioning

Three versions appear in every audit record. `model_version` is the MLflow registered model name and version plus the ONNX file hash. `policy_version` is the semantic version in the header of `policy/policy.md`; any edit bumps it and triggers a Gate 2 re-run (see [Development setup and contributing](14-dev-setup.md)). `threshold_config_version` names a YAML file in `src/api/thresholds/` with one row per target group and a `strict` column. All runtime configuration comes from environment variables listed in the dev setup doc; the reasoner provider, thresholds file and model path are the three values that change between environments.

## Security basics

- Secrets live in `.env` locally and in the Space or VPS secret store in deployment; never in git. The labeler signing key exists only on the VPS.
- The dashboard uses session login with hashed passwords behind Caddy TLS; service-to-service calls use an API key header; CORS is restricted to the dashboard origin.
- The public demo endpoint is rate-limited per IP and returns bands and spans, not calibrated probabilities, because model stealing with a surrogate makes evasive generation 13 to 21 times faster ([HateBench](https://arxiv.org/html/2501.16750)).
- Database roles are split: the API role cannot update or delete `audit_log`; the dashboard role cannot read `posts.text_raw` for items outside its queue.

## Observability

Metrics emitted per stage: ingest cursor age and gap count; events per second and duplicate rate; fast-tier p50 and p95 latency and batch size; band distribution (`pass`, `escalate`, `auto_label` shares) per target; reasoner latency, token counts, cache-hit rate, validation failures, fallbacks and daily cost; aggregator signals per day; queue depth and time to review; labels emitted and negated; reviewer overturn rate; escalation rate.

Weekly reports produced by stage 8: per-functionality HateCheck accuracy, Jigsaw subgroup AUCs, escalation rate, reviewer overturn rate, cost per thousand posts, and the drift suite flip rate, each defined in the [Evaluation plan](07-evaluation-plan.md) and surfaced on the dashboard's monitoring page.
