# Full System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A runnable end-to-end hate speech and harassment moderation cascade: fast tier, router, policy reasoner, harassment aggregator, review queue API and dashboard, Bluesky labeler, Discord bot, evaluation harness with the six gates.

**Architecture:** Python package `hhd` under `src/` implements stages 1 to 8 as small modules that pass pydantic models from `hhd.schemas` between them. A FastAPI service exposes scoring, moderation, queue, appeals and audit endpoints over SQLite (PostgreSQL via `HHD_DATABASE_URL`). A Next.js dashboard consumes the API. A TypeScript Skyware labeler applies Bluesky labels. The evaluation harness in `eval/` scores any `Scorer` against the six gates.

**Tech Stack:** Python 3.12, pydantic v2, transformers, torch (CPU), onnxruntime, FastAPI, SQLAlchemy, websockets, discord.py, anthropic, openai, pytest; Node 24, Next.js 15 App Router, TypeScript, Skyware.

## Global Constraints

- No Docker and no GPU on the dev machine. Everything must run CPU-only; training scripts are written to run on Colab or Kaggle.
- Field names and label vocabularies come from `src/hhd/schemas.py` and must not be renamed.
- Secrets only via environment variables prefixed `HHD_` (see `src/hhd/config.py`, `.env.example`). Never commit `.env`.
- Never delete on Bluesky. Labels only: `warn`, `hide`.
- Every decision writes an `AuditRecord`.
- Examples of abusive text in tests use placeholders like `[group]`, never real slurs.
- Tests: `pytest` from repo root; new code ships with tests; model downloads are mocked or skipped when offline (`@pytest.mark.skipif(not os.getenv("HHD_ONLINE_TESTS"))`).
- Commit after each task with a conventional commit message.

---

## Shared interfaces (already written; read before coding)

- `src/hhd/schemas.py`: `PostRecord`, `ScoreRecord` (with `.risk`, `.top_target`), `Scorer` protocol (`model_version`, `score_texts(list[str]) -> list[ScoreRecord]`), `RouterDecision`, `ReasonerOutput`, `AggregatorSignal`, `Decision`, `ModerationResult`, `ReviewDecision`, `Appeal`, `AuditRecord`.
- `src/hhd/config.py`: `Settings` (env prefix `HHD_`), `get_settings()`.
- `policy/policy.md`: clause ids H1-H5, R1-R6, O1-O5, E1-E6, C-series.

---

### Task 1: Normalisation (stage 2)

**Files:** Create `src/hhd/normalise/text.py`, `src/hhd/normalise/__init__.py`; Test `tests/test_normalise.py`.

**Produces:** `normalise_text(text: str) -> str` (NFKC, homoglyph fold via confusables map, leetspeak fold `@->a 3->e 1->l 0->o $->s`, collapse repeated chars to 2, repair single-char spacing like `h a t e`, strip zero-width chars, lowercase-preserving), `detect_lang(text) -> str` (langdetect, `"und"` on failure), `dedupe_key(text) -> str` (sha1 of normalised, whitespace-collapsed text), `normalise_post(post: PostRecord) -> PostRecord` (fills `text_norm`, `lang`).

Tests: homoglyph `һаtе` folds to `hate`; `h a t e` -> `hate`; `@ss` -> `ass`; zero-width removed; dedupe_key equal for case/space variants.

### Task 2: Fast tier inference (stage 3)

**Files:** Create `src/hhd/models/fast_tier.py`, `src/hhd/models/multihead.py`, `src/hhd/models/export_onnx.py`, `src/hhd/models/train_multihead.py`, `src/hhd/models/__init__.py`; Test `tests/test_fast_tier.py`.

**Produces:**
- `class HFHateScorer(Scorer)`: wraps `cardiffnlp/twitter-roberta-base-hate-latest` (binary hate). Maps to `ScoreRecord`: `hate3={"hate": p, "offensive": 0, "normal": 1-p}`, `toxic=p`, `harass_type`, `target`, `severity` derived heuristically (severity 2 if p>0.9, 1 if >0.5 else 0), `rationale` from attention-free token saliency (gradient × input or simple leave-one-out on top-k tokens). `score_texts` batches with `max_length=128`.
- `class MultiHeadModel(nn.Module)`: shared `AutoModel` encoder + six heads (`hate3` 3-way, `toxic` 1, `harass_type` 4 sigmoid, `target` 10 sigmoid, `severity` 4-way, `rationale` token-level 1 sigmoid). `forward(input_ids, attention_mask) -> dict[str, Tensor]`. Masked multi-task loss `compute_loss(outputs, labels, masks)` where missing heads are masked out.
- `class MultiHeadScorer(Scorer)`: loads a `MultiHeadModel` checkpoint dir or ONNX file and returns full `ScoreRecord`s.
- `train_multihead.py`: CLI `python -m hhd.models.train_multihead --data data/processed/train.parquet --out models/fast-0.1.0 --epochs 3 --lr 2e-5 --batch 32`. Reads a parquet with columns `text, hate3, toxic, harass_type (list), target (list), severity, rationale_spans (list)`, missing values allowed (masked). Logs to MLflow if available.
- `export_onnx.py`: CLI exporting the checkpoint to ONNX and INT8 dynamic quantisation via onnxruntime.
- `get_scorer(settings) -> Scorer`: picks `MultiHeadScorer` if `fast_model_dir`/`fast_onnx_path` set, else `HFHateScorer`.

Tests: `MultiHeadModel` with a tiny random config (`hidden_size=16`) produces heads of the right shapes; loss masks missing heads; `HFHateScorer` online test skipped unless `HHD_ONLINE_TESTS=1`; a `FakeScorer` fixture in `tests/conftest.py` returning deterministic scores for strings containing `[hate]` / `[insult]` markers.

### Task 3: Confidence router (stage 4)

**Files:** Create `src/hhd/router.py`, `config/thresholds.yaml`; Test `tests/test_router.py`.

**Produces:** `class Router` with `__init__(settings, thresholds: dict | None)`, `route(score: ScoreRecord) -> RouterDecision`. Thresholds YAML: `default: {low: 0.30, high: 0.92, strict: 0.97}` plus optional per-target overrides keyed by target group. Band: `pass` if risk < low, `auto_label` if risk >= high, else `escalate`. `reason` string names the threshold used.

### Task 4: Policy reasoner (stage 5)

**Files:** Create `src/hhd/reasoner/prompt.py`, `src/hhd/reasoner/providers.py`, `src/hhd/reasoner/reasoner.py`, `src/hhd/reasoner/schema.json`; Test `tests/test_reasoner.py`.

**Produces:**
- `build_messages(policy_text, post: PostRecord, parent_text: str | None, thread_summary: str | None, score: ScoreRecord) -> tuple[str, list[dict]]` returns (system_prompt, messages). System prompt embeds the policy and the strict JSON schema; instructs: follow decision procedure in policy section 9; cite one clause id; temperature 0.
- Providers: `class StubProvider` (rule-based on `[hate]`, `[insult]`, `[threat]` markers, used in tests and offline demo), `class AnthropicProvider(model)`, `class OpenAIProvider(model, base_url=None)` (also serves `local` via base_url). Each has `complete(system, messages, timeout_s) -> tuple[str, dict]` returning raw text and usage.
- `class PolicyReasoner(settings, provider=None)`: `judge(post, score, parent_text=None, thread_summary=None) -> ReasonerOutput`; parses JSON (strip code fences), validates with pydantic, retries `settings.reasoner_retries` on invalid JSON, on total failure returns `ReasonerOutput(violation=False, category="none", ..., policy_clause="none", rationale="reasoner_failed", confidence=0.0)`.
- `load_policy(path) -> tuple[str, str]` returns (text, version parsed from the policy's "Status"/version line, fallback `policy-1.0.0`).

Tests use StubProvider and a provider that returns fenced/invalid JSON once then valid.

### Task 5: Harassment aggregator (stage 6)

**Files:** Create `src/hhd/aggregate/aggregator.py`; Test `tests/test_aggregator.py`.

**Produces:** `class HarassmentAggregator(settings)` holding an in-memory store of flagged events `(author_id, target_id, post_id, ts)` with `add_flagged(post: PostRecord, target_id: str, ts: datetime) -> list[AggregatorSignal]` and `evaluate(target_id, now) -> list[AggregatorSignal]`. `pile_on`: distinct flagged authors replying to `target_id` within `pile_on_window_hours` >= `pile_on_min_authors` (alert) or >= `pile_on_watch_authors` (watch). `repeat_targeting`: same author flagged against the same target on >= `repeat_min_days` distinct days within `repeat_window_days` (alert) / `repeat_watch_days` (watch). Also `load_from_rows(rows)` to rebuild from storage.

### Task 6: Storage and audit (stage 7/8 persistence)

**Files:** Create `src/hhd/storage/db.py`, `src/hhd/storage/repo.py`, `src/hhd/audit.py`; Test `tests/test_storage.py`.

**Produces:** SQLAlchemy 2.0 models: `posts`, `scores`, `results` (ModerationResult JSON), `reviews`, `appeals`, `audit` (append-only; no update/delete methods), `flagged_events`, `training_store`. `class Repo(engine)` with `save_result(result: ModerationResult)`, `queue(limit, offset, min_severity) -> list[ModerationResult]` (needs_review and no review yet), `get_result(post_id)`, `save_review(review: ReviewDecision)` (also appends to `training_store`), `create_appeal(appeal)`, `resolve_appeal(post_id, status, resolver_id)`, `list_appeals(status)`, `append_audit(record)`, `list_audit(limit, offset)`, `add_flagged_event(...)`, `flagged_events(since)`, `stats()` (counts, escalation rate, overturn rate = reviews where reviewer action != system action / reviews). `init_db(url) -> engine`. `make_audit(result_or_review, settings, automated: bool, reviewer_id=None) -> AuditRecord` in `audit.py`; `content_ref` = sha256 of uri or post_id.

### Task 7: Pipeline orchestration and actions

**Files:** Create `src/hhd/pipeline.py`, `src/hhd/actions/labeler_client.py`, `src/hhd/actions/discord_actions.py`, `src/hhd/actions/policy_matrix.py`; Test `tests/test_pipeline.py`.

**Produces:**
- `policy_matrix.decide(category, severity, platform, band, strict_threshold_met: bool) -> Decision.action`: Bluesky: severity 3 -> `hide` label suggestion but still `warn` applied automatically and `hide` only after review unless strict; severity 2 -> `warn`; 0-1 -> `none`. Discord: `delete` only if severity 3 and strict; `timeout` if severity 3; `warn` for 2 (message to user); else none. `needs_review` true for all escalated, all `hide`/`delete`/`timeout`, and any H5 clause.
- `class Pipeline(settings, scorer, router, reasoner, aggregator, repo, actions: list[ActionSink])` with `process(post: PostRecord, parent_text=None) -> ModerationResult`: normalise -> score -> route -> (escalate ? reasoner) -> if flagged add to aggregator and attach signals -> decision via matrix -> save -> audit -> dispatch actions. `ActionSink` protocol `apply(result: ModerationResult) -> None`.
- `LabelerClient(base_url, token)`: `apply(result)` POSTs `{uri, cid, label}` to the labeler's `/label` endpoint when action in {warn, hide}; `negate(uri, label)`.
- `discord_actions.DiscordSink(bot)`: applies timeout/delete/warn via discord.py objects (unit-tested with fakes).

### Task 8: FastAPI service

**Files:** Create `src/hhd/api/app.py`, `src/hhd/api/deps.py`, `src/hhd/api/routes_*.py`, `src/hhd/cli.py`; Test `tests/test_api.py` (TestClient with FakeScorer + StubProvider).

**Endpoints** (bearer token `HHD_API_TOKEN` on everything except `/health`): `GET /health`; `POST /score {texts: [..]} -> ScoreRecord[]`; `POST /moderate {post: PostRecord, parent_text?} -> ModerationResult`; `GET /queue?limit&offset&min_severity`; `GET /results/{post_id}`; `POST /reviews {ReviewDecision}`; `POST /appeals`, `GET /appeals?status`, `POST /appeals/{post_id}/resolve {status, resolver_id}`; `GET /audit?limit&offset`; `GET /stats`; `GET /policy` (text + version); `GET/PUT /settings/strength` (Low/High knob: Low = thresholds × 1.0, High = low threshold lowered to 0.2 and high to 0.85) and `GET/PUT /settings/allowlist` (keywords that force `pass`). CORS open for localhost:3000. `hhd` CLI: `hhd api` (uvicorn), `hhd score "text"`, `hhd jetstream`, `hhd discord`, `hhd eval --gate N`.

### Task 9: Ingestion (stage 1)

**Files:** Create `src/hhd/ingest/jetstream.py`, `src/hhd/ingest/discord_bot.py`, `src/hhd/ingest/pseudonym.py`; Test `tests/test_ingest.py`.

**Produces:** `pseudonymise(did_or_id: str, salt: str) -> str` (sha256 hex[:16]). `parse_jetstream_event(obj: dict) -> PostRecord | None` (handles `commit` events for `app.bsky.feed.post` create; extracts text, reply parent/root uris, `uri=at://did/app.bsky.feed.post/rkey`, `cid`). `async run_jetstream(settings, handler: Callable[[PostRecord], Awaitable[None]], cursor_path)` with reconnect, cursor checkpoint every 1000 events, `wantedCollections=app.bsky.feed.post`. `make_discord_bot(settings, handler)` returning a `discord.Client` with `message_content` intent that converts messages to `PostRecord(platform="discord")` and calls handler; the handler posts to the API `/moderate`.

### Task 10: Evaluation harness (gates 1 to 6)

**Files:** Create `eval/__init__.py`, `eval/datasets.py`, `eval/metrics.py`, `eval/gates.py`, `eval/hatecheck.py`, `eval/bias.py`, `eval/bench.py`, `eval/drift.py`, `eval/adversarial.py`, `eval/report.py`, `eval/run.py`, `eval/data/drift_suite.jsonl` (50 neologism/template items with placeholders), `eval/data/adversarial_transforms.py`; Test `tests/test_eval.py`.

**Produces:** dataset loaders returning `pandas.DataFrame[text, label, ...]` for HateXplain (3-class, majority vote), Davidson, HateCheck (`Paul/hatecheck`), Civil Comments identity subset, OLID via `cardiffnlp/tweet_eval` `offensive`, ConvoKit CGA-CMV (optional), own corpus parquet; all loaders accept `max_rows` and cache under `data/raw`. Metrics: `macro_f1`, `auroc`, `pr_auc`, `per_functionality_accuracy(df, preds)`, Jigsaw `subgroup_auc`, `bpsn_auc`, `bnsp_auc`, `power_mean(p=-5)`, `bias_score`, `aae_sae_fpr(df_with_dialect_col)`. `gates.run_gate(n, scorer, cfg) -> GateResult{name, metrics, passed, details}`; `report.render(results) -> markdown table` written to `reports/gates/<date>-<model_version>.md`. `bench.measure(scorer, texts, n) -> {median_ms, p95_ms, cost_per_1k}` with cost from a `pricing.yaml`. `drift.run(scorer, suite_path, baseline_path)` flags label flips > 5 percent. `adversarial.transforms` (homoglyph, leet, spacing, punctuation insertion) and `adversarial.flip_rate(scorer, texts)`. `python -m eval.run --gates 1 2 --scorer fake|hf|multihead --max-rows 2000`. Tests run with `FakeScorer` and tiny in-memory frames; dataset downloads skipped offline.

### Task 11: Dashboard (Next.js review queue)

**Files:** Create `dashboard/` (Next.js 15 App Router, TypeScript, no Tailwind dependency required; plain CSS modules fine). Pages: `/` queue with keyboard triage (j/k move, a approve system decision, r reject = action none, h hide, w warn, e escalate note), span highlights from `score.rationale`, cited clause, confidence, aggregator signals badge; `/appeals`; `/audit`; `/stats` (escalation rate, overturn rate, counts); `/settings` (strength knob, allow-list). `lib/api.ts` typed client using `NEXT_PUBLIC_HHD_API_URL` and `NEXT_PUBLIC_HHD_API_TOKEN`. `npm run build` must pass. Include `dashboard/README.md`.

### Task 12: Bluesky labeler (Skyware, TypeScript)

**Files:** Create `labeler/` with `package.json`, `src/index.ts`, `README.md`, `.env.example`. Uses `@skyware/labeler` `LabelerServer` with labels `warn` and `hide` declared; exposes a tiny HTTP endpoint `POST /label {uri, cid, label, negate?}` protected by `HHD_LABELER_TOKEN` that calls `server.createLabel`. Document setup: `npx @skyware/labeler setup`, DID, signing key, port 4100. `npm run build` must pass (tsc).

### Task 13: Scripts, config, CI, notebooks, env

**Files:** Create `scripts/download_datasets.py` (HF datasets listed in docs/05, writes manifest with sha256 + row counts to `data/manifest.json`), `scripts/build_training_set.py` (maps datasets to heads per docs/05 head-mapping, writes `data/processed/train.parquet`, `val.parquet`), `scripts/seed_demo.py` (posts 30 placeholder posts through the pipeline with FakeScorer + StubProvider so the dashboard has data), `notebooks/train_colab.ipynb` (clones repo, installs, runs train_multihead, export_onnx, uploads to Drive), `.env.example`, `config/thresholds.yaml`, `config/pricing.yaml`, `.github/workflows/ci.yml` (ruff + pytest on 3.12, dashboard build, labeler build), `docker-compose.yml` (postgres + api, optional), `Makefile` or `scripts/dev.ps1` with `api`, `dash`, `labeler`, `seed`, `test` targets.

---

## Self-review

Spec coverage: stages 1 to 8 map to tasks 9, 1, 2, 3, 4, 5, 7/8/11/12, 6/10. Gates 1 to 6 map to task 10. Policy-as-prompt: task 4 loads `policy/policy.md`. Audit DSA fields: `AuditRecord` in schemas, task 6. Strength knob and allow-list: task 8/11. Training on free GPU: task 2 + 13 notebook. Type consistency: all cross-task names are defined in `schemas.py` or in the Produces blocks above.
