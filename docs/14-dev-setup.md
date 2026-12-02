# Development setup and contributing

**Status:** Draft v0.1 · **Last updated:** 2026-12-01 · **Owner:** TBD

## Purpose

This document gets a new team member from a blank machine to a running local pipeline, a passing test suite and a first pull request. It covers prerequisites, the repository layout, environment and dataset setup, how to run each service and the evaluation harness, secrets, CI, and the conventions the team follows. Read it before touching code; read the [Architecture](04-architecture.md) to understand what you are running and the [Data plan](05-data-plan.md) before downloading anything.

## Prerequisites

- Python 3.11 or newer, with `venv`.
- Node 22 or newer with npm, for the dashboard and the Skyware labeler.
- Docker with Docker Compose.
- Git.
- A Hugging Face account and access token, needed for gated datasets ([ToxiGen GitHub](https://github.com/microsoft/TOXIGEN)) and for pushing models and the demo Space.
- Optional: an Anthropic API key and an OpenAI API key for the live reasoner path; note that Anthropic has no free tier and a $5 minimum credit purchase ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)).
- A Bluesky account dedicated to the labeler, plus a domain with SSL, which the Skyware labeler requires ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)).
- A Discord test server you administer and a bot application; the Message Content intent can be toggled in the Developer Portal without review while the bot is below 10,000 users ([Discord docs](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review)).

## Repository layout

```
README.md              project overview, written by the coordinator
docs/                  this documentation set
data/                  raw/ interim/ processed/; git-ignored except manifests/*.json with checksums
policy/policy.md       versioned moderation policy text; also the reasoner system prompt
src/ingest/            Jetstream consumer and Discord listener (stage 1)
src/normalise/         canonicalisation, language id, dedupe (stage 2)
src/models/            fast-tier training, ONNX export, inference (stage 3)
src/reasoner/          policy prompt builder, JSON schema, provider adapters (stage 5)
src/aggregate/         harassment aggregator job (stage 6)
src/actions/           Skyware labeler client (Node) and Discord actions (stage 7)
src/api/               FastAPI service: scoring, router, queue API, audit log (stages 4, 7, 8)
dashboard/             Next.js App Router review queue and monitoring pages
eval/                  harness, six gates, HateCheck, bias, drift and adversarial suites
scripts/               dataset download, manifest generation, annotation tooling
tests/                 pytest suites mirroring src/
```

## Environment setup

```bash
git clone <repo-url> hate-harassment-moderation
cd hate-harassment-moderation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
pre-commit install
cp .env.example .env             # then fill in the values described under Secrets
```

```bash
cd dashboard && npm install && cd ..
cd src/actions/labeler && npm install && cd ../../..
```

`requirements.txt` pins PyTorch, `transformers`, `datasets`, `evaluate`, `onnxruntime`, `optimum`, `fastapi`, `uvicorn`, `sqlalchemy`, `psycopg`, `pydantic`, `mlflow`, `detoxify`, `convokit` and the provider SDKs; `requirements-dev.txt` adds `pytest`, `ruff`, `black`, `mypy` and `pre-commit`.

## Dataset access

Run `python scripts/download_datasets.py --all` after the steps below; it writes each dataset under `data/raw/<name>/` and a manifest with SHA-256 checksums under `data/manifests/`. Everything in `data/` except the manifests is git-ignored.

1. **Hugging Face token.** `huggingface-cli login` or set `HF_TOKEN`. Davidson, HateXplain, Measuring Hate Speech, Civil Comments and Jigsaw Unintended Bias, SBIC and HateCheck download without gating ([HF tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval); [HateCheck card](https://huggingface.co/datasets/Paul/hatecheck)). SBIC's dataset viewer is disabled because it uses a loading script, so it is fetched with `datasets` rather than inspected online ([SBIC card](https://huggingface.co/datasets/allenai/social_bias_frames)).
2. **ToxiGen.** Loading requires an authenticated HF token; the card asks you to fill in a Microsoft form, which the GitHub README describes as optional and used for tracking community use ([ToxiGen card](https://huggingface.co/datasets/toxigen/toxigen-data); [ToxiGen GitHub](https://github.com/microsoft/TOXIGEN)). Fill it in anyway. Lands in `data/raw/toxigen/`.
3. **Implicit Hate Corpus.** Complete the short survey linked from the repository, which returns a roughly 2 MB zip under an MIT licence; unzip into `data/raw/implicit_hate/` ([SALT-NLP repo](https://github.com/SALT-NLP/implicit-hate)).
4. **DynaHate.** Cloned from GitHub into `data/raw/dynahate/`, CC BY 4.0, using release v0.2.3 which removed duplicates ([DynaHate repo](https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset)).
5. **ConvoKit.** `python -c "from convokit import Corpus, download; Corpus(download('conversations-gone-awry-cmv-corpus'))"` fetches the CMV corpus; move it to `data/raw/cga_cmv/` ([ConvoKit](https://convokit.cornell.edu/documentation/awry_cmv.html)).
6. **Own corpus.** Collected by `scripts/collect_threads.py` only after the de-identification steps in the [Data plan](05-data-plan.md) and annotated with `scripts/annotate.py`; lands in `data/interim/own_corpus/`.

Never download tweet-id-only datasets for rehydration; X charges $0.005 per post read with no free lookups ([X API pricing](https://docs.x.com/x-api/getting-started/pricing)).

## Running local services

```bash
docker compose up -d postgres          # PostgreSQL on localhost:5432
alembic upgrade head                   # apply the schema
```

For a laptop without Docker, set `DATABASE_URL=sqlite:///dev.db` in `.env`; the same schema and migrations apply, and tests run on SQLite by default. `docker compose up` with no service name starts `postgres`, `api` and `dashboard` together.

## Running the pieces

**Evaluation harness.**

```bash
python -m eval.run --gates 1,2,3,4 --model cardiffnlp/twitter-roberta-base-hate-latest --out runs/baseline
python -m eval.run --gates all --model models/fast-tier.onnx --thresholds src/api/thresholds/thr-dev.yaml
python -m eval.hatecheck --model models/fast-tier.onnx     # Gate 2 only, per-functionality CSV
```

**Training on Colab or Kaggle.** The entry point is `src/models/train_colab.ipynb`, a thin notebook that clones the repository, installs requirements and runs `python -m src.models.train --config src/models/configs/fast_tier.yaml`. In a fresh session:

```bash
!git clone <repo-url> && cd hate-harassment-moderation && pip install -r requirements.txt
!huggingface-cli login --token $HF_TOKEN
!python -m src.models.train --config src/models/configs/fast_tier.yaml --seed 42 --checkpoint-dir /content/drive/MyDrive/ckpt
```

Checkpoint every epoch to Drive or a Kaggle dataset: Colab sessions are capped at 12 hours and not guaranteed ([Colab FAQ](https://research.google.com/colaboratory/faq.html)), and Kaggle's quota is reported by third parties at about 30 GPU hours per week ([aimultiple](https://aimultiple.com/free-cloud-gpu)). MLflow runs are logged to `MLFLOW_TRACKING_URI`; on Colab use a local `mlruns/` folder and sync it with `scripts/mlflow_sync.py`.

**Export to ONNX INT8.**

```bash
python -m src.models.export --checkpoint ckpt/best --out models/fast-tier.onnx --quantize int8
python -m src.models.parity --fp32 ckpt/best --onnx models/fast-tier.onnx    # logit and macro-F1 parity checks
```

**FastAPI service.** `uvicorn src.api.main:app --reload --port 8000`; health at `/healthz`, scoring at `POST /score`, queue API under `/queue`.

**Dashboard.** `cd dashboard && npm run dev`, served on `http://localhost:3000` with `HHD_API_URL=http://localhost:8000` and `HHD_API_TOKEN` in `dashboard/.env.local` (server-side only; the dashboard proxies API calls through `/api/hhd/*`).

**Labeler.** `cd src/actions/labeler && npx @skyware/labeler setup` once, which registers the labeler on the dedicated account, then `npm run start`; the official client caches labeler definitions for six hours, so expect delay after changing label definitions ([atproto moderation docs](https://raw.githubusercontent.com/bluesky-social/atproto/main/packages/api/docs/moderation.md)). The ingestion consumer runs with `python -m src.ingest.jetstream_consumer --collections app.bsky.feed.post`; the Discord bot with `python -m src.ingest.discord_listener`.

## Secrets handling

Secrets live only in `.env` locally, in Space secrets for the demo, and in the VPS secret store. `.env` is git-ignored and `.env.example` lists every key with a placeholder. The pre-commit hook runs a secret scanner and blocks commits containing key-shaped strings.

| Variable | Used by | Meaning |
|---|---|---|
| `HF_TOKEN` | scripts, training | Dataset gating and model upload |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | `src/reasoner/` | Live reasoner providers; optional |
| `GROQ_API_KEY` | `src/reasoner/` | Batch-only preview of `openai/gpt-oss-safeguard-20b`; optional |
| `REASONER_PROVIDER` | `src/reasoner/` | `gpt_oss_safeguard`, `anthropic` or `openai` |
| `REASONER_DAILY_COST_CAP_USD` | `src/reasoner/` | Circuit breaker |
| `DATABASE_URL` | all services | PostgreSQL URL or `sqlite:///dev.db` |
| `PSEUDONYM_HMAC_KEY` | `src/ingest/`, `src/api/` | Key for author and content pseudonyms; rotating it breaks joins, so treat as permanent |
| `BSKY_LABELER_HANDLE`, `BSKY_LABELER_APP_PASSWORD` | `src/actions/labeler` | Dedicated labeler account; use an app password, never the main password |
| `LABELER_SIGNING_KEY` | `src/actions/labeler` | Label signing key; exists only on the VPS |
| `DISCORD_BOT_TOKEN`, `DISCORD_GUILD_IDS` | `src/ingest/`, `src/actions/` | Bot token and the servers it may act in |
| `DASHBOARD_SESSION_SECRET`, `API_INTERNAL_KEY` | `src/api/`, `dashboard/` | Session signing and service-to-service auth |
| `MLFLOW_TRACKING_URI` | training, eval | Local path or the VPS server |
| `THRESHOLDS_FILE`, `MODEL_PATH`, `POLICY_PATH` | `src/api/` | The three values that differ between environments |

## Testing and CI

Tests live in `tests/` and mirror `src/`: `tests/normalise/` (property tests for idempotence and length bounds), `tests/models/` (shape and parity checks on a tiny fixture model), `tests/reasoner/` (schema validation, repair prompt, fallback, with recorded provider responses), `tests/api/` (router bands, audit append-only behaviour), `tests/aggregate/` (pile-on and repeat-targeting fixtures), `tests/eval/` (metric implementations checked against hand-computed values, including the p = -5 power mean). Run `pytest -q`; integration tests needing PostgreSQL are marked `@pytest.mark.pg` and skipped without `DATABASE_URL`.

GitHub Actions jobs on every pull request:

- `lint`: `ruff check`, `black --check`, `mypy src`.
- `test`: `pytest` on SQLite, then on a PostgreSQL service container.
- `dashboard`: `npm ci`, `eslint`, `tsc --noEmit`, `next build`.
- `labeler`: `npm ci`, `tsc --noEmit`.
- `eval-smoke`: Gate 2 on a 300-case HateCheck sample with the fixture model, to catch harness regressions, not to report numbers.
- `policy-check`: fails if `policy/policy.md` changed without a bump of the version in its header and a linked Gate 2 run id in the pull request body.

## Branch, commit and pull-request conventions

- `main` is protected; all work happens on branches named `feat/<area>-<topic>`, `fix/<area>-<topic>`, `data/<dataset>`, `eval/<suite>` or `policy/<change>`.
- Commits follow Conventional Commits (`feat(reasoner): add anthropic adapter`), one logical change per commit.
- Pull requests use the template: what changed, why, how it was tested, and, for anything touching a model, thresholds or the policy, the release table from the [Evaluation plan](07-evaluation-plan.md) with the MLflow run id. One approving review is required; the author never merges their own model promotion.
- Never commit anything under `data/` except manifests, and never commit checkpoints, ONNX files or `.env`.

## Code style

Python: `ruff` and `black` at line length 100, type hints on all public functions, Google-style docstrings, `pydantic` models for every record in the data contracts, no bare `except`. TypeScript: `strict` mode, ESLint with the Next.js config, Prettier defaults, server components by default in the dashboard. Logging is structured JSON with the three version strings (model, policy, thresholds) attached to every pipeline log line. British spelling in docs and user-facing strings, matching the fixed vocabulary.

## Contributor checklists

**Adding a dataset.**
1. Confirm the licence allows training and that the text ships with the data; record the licence and any ambiguity in the manifest.
2. Add a loader in `scripts/download_datasets.py` and a manifest with checksums.
3. Add a mapping in `src/models/label_maps.py` that assigns the dataset only to heads whose definition it matches, with masks for the rest.
4. Add a datasheet stub in the [Data plan](05-data-plan.md) and a split definition in `eval/splits/`.
5. Run Gates 1 to 4 and attach the table to the pull request.

**Adding or changing a model.**
1. Train from a config under `src/models/configs/` with the three fixed seeds; log to MLflow.
2. Export to ONNX INT8 and pass the parity checks.
3. Run all six gates and the adversarial suite; fill in the release table.
4. Update the model card; register the model with the `challenger` alias. Promotion to `champion` follows the rule in the [Model plan](06-model-plan.md).

**Changing the policy.**
1. Edit `policy/policy.md` and bump its version in the header, since the policy is the reasoner prompt and the audit log records which version decided each item.
2. Re-run Gate 2 with the reasoner on the new policy and attach the per-functionality table; `policy-check` will not pass without it.
3. If a clause id changed, update the clause index used by reasoner validation and the dashboard's clause display.
4. Record the change in the [Decision log](15-decision-log.md) if it alters scope, and in the [Moderation policy](08-moderation-policy.md) changelog.
