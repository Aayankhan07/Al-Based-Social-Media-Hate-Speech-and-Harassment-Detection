# Deployment runbook

**Status:** Draft v0.1 · **Last updated:** 2026-12-02 · **Owner:** Backend engineer (deployment), ethics and compliance owner (go-live checklist)

## Purpose

Phase 3 was built offline. Live collection waits for ethics approval (not before 1 March 2027), and the VPS, domain, Bluesky labeler account and Discord bot application do not exist yet. Everything that can run without them already runs end to end against recorded and synthetic traffic: the Jetstream consumer in replay mode, the pipeline, the review queue, appeals, the training-store write-back, the labeler bridge (answered in-process) and the Article 17 audit export. This runbook lists what to create, in order, so that going live is a configuration change rather than new code.

Read the [Architecture](04-architecture.md) for what each component does and [Ethics, privacy and compliance](11-ethics-privacy-compliance.md) for the rules the go-live checklist enforces.

## What runs today and what waits

| Component | Offline today | Needs before going live |
|---|---|---|
| Jetstream consumer | `hhd ingest replay <file.jsonl>` through the same `consume` path as live | Ethics approval reference, `HHD_LIVE_INGEST_APPROVED=true`, a real pseudonym key |
| Pipeline and API | `/v1/*` on SQLite or PostgreSQL | VPS, domain, TLS, a long random `HHD_API_TOKEN` |
| Review queue and appeals | Dashboard against a local API | Dashboard behind authentication on the VPS |
| Labeler | `npm run build`; labels answered in-process by `offline_labeler` | Bluesky labeler account, signing key, public HTTPS endpoint |
| Discord bot | Decisions run through `DiscordSink` in dry-run | Bot application, test server, intents, mod-log channel |
| Audit log | Export and validator: `hhd audit export`, `hhd audit validate` | Nothing; runs as is |

## Offline drill (run this before every deployment)

```bash
# Synthetic fixture (a few hundred events) and the replay command
python scripts/make_jetstream_fixture.py
hhd ingest replay data/fixtures/jetstream_sample.jsonl --db sqlite:///data/replay.db

# One full day of flagged traffic: ingest, queue, reviews, appeals, Discord dry-run, audit export
python scripts/replay_day.py            # about 3,000 posts; writes data/drill/report.json
```

The drill exits non-zero if any check fails: queue cleared, every exported record carrying all Article 17 fields (JSONL and CSV), hash chain intact, audit table rejecting UPDATE and DELETE, no post decided twice across redeliveries and a second replay, author deletions honoured, no raw DID or handle in stored text, appeals exercised with negation, appeals decided by a different reviewer, write-back to the training store, `pile_on` and `repeat_targeting` firing, Discord enforcement only above the strict threshold, and the live gate closed without approval.

## 1. VPS

1. Rent a small VPS: 2 vCPU, 4 GB RAM, 40 GB disk, Ubuntu 24.04 LTS, in an EU region if possible. The posts-only Jetstream stream is about 850 MB a day compressed and one instance has served twelve consumers from a $5 per month machine ([jazco.dev](https://jazco.dev/2024/09/24/jetstream/)), so the fast tier is the sizing constraint, not the stream.
2. Create a non-root user with sudo, install your SSH key, and disable password and root login in `/etc/ssh/sshd_config`.
3. Firewall: `ufw allow OpenSSH`, `ufw allow 80,443/tcp`, `ufw enable`. PostgreSQL (5432), the API (8000), the labeler (4100) and the dashboard (3000) stay on loopback; Caddy is the only public listener.
4. Enable `unattended-upgrades`. Install Docker Engine with the compose plugin, Node.js 20 LTS and Caddy.
5. Clone the repository to `/srv/hhd`, copy `.env.example` to `.env` (mode 600, owned by the service user) and fill it in from the table below.

## 2. Domain, DNS and TLS

Buy one domain and create A (and AAAA) records pointing at the VPS for three names:

| Name | Serves | Public? |
|---|---|---|
| `labeler.example.org` | Skyware labeler XRPC endpoints (`com.atproto.label.subscribeLabels`, `queryLabels`) | Yes; subscribers' clients connect here |
| `api.example.org` | FastAPI `/v1/*` | Only `/health` needs to be public; everything else needs the bearer token |
| `queue.example.org` | Next.js dashboard | Behind authentication |

Caddy obtains and renews certificates automatically. A minimal `/etc/caddy/Caddyfile`:

```
labeler.example.org {
    @private path /label
    respond @private 404          # POST /label is only for the API on loopback
    reverse_proxy 127.0.0.1:4100
}

api.example.org {
    reverse_proxy 127.0.0.1:8000
}

queue.example.org {
    basic_auth {
        # caddy hash-password --plaintext '<long passphrase>'
        reviewer <bcrypt hash>
    }
    reverse_proxy 127.0.0.1:3000
}
```

The API itself reaches the labeler on `http://127.0.0.1:4100/label` (`HHD_LABELER_URL`), so the private route never crosses the public listener. The dashboard must sit behind authentication (NFR-10); basic auth over TLS is enough for a team of reviewers, and the dashboard keeps the API token server-side.

## 3. PostgreSQL

1. Set `HHD_DB_PASSWORD` in `.env` and start the database: `docker compose up -d db`.
2. The API creates its tables on first start (`init_db` runs SQLAlchemy `create_all`) and installs the append-only guard on the `audit` table: a trigger that raises on any UPDATE or DELETE. `create_all` only creates missing tables; it never alters an existing one. The one exception so far is the set of triage columns on `results` (`has_signal_alert`, `signal_authors`, `signal_kinds`, `risk`, `thread_root`): on startup `ensure_result_columns` checks for them and, on a database created before they existed (SQLite or PostgreSQL), adds each missing one with `ALTER TABLE results ADD COLUMN`, creates its index and backfills the values from the stored payloads. It is idempotent and does nothing on a current database. It holds a write lock while it backfills, so on a large database run it once during a maintenance window (`python -c "from hhd.storage.db import init_db; init_db('<url>')"`) before restarting the API. Any other column change ships as a new table or as a hand-written `ALTER TABLE` recorded in the decision log. There is no Alembic setup yet; adopt it at the next migration.
3. Database roles. The compose file connects as the owner role, which is acceptable for a single-team deployment because the trigger blocks audit mutations whatever the role. For the stricter split in the architecture, create an `hhd_api` role, grant it `SELECT, INSERT, UPDATE, DELETE` on all tables except `audit`, grant only `SELECT, INSERT` on `audit` and `USAGE` on its sequence, and point `HHD_DATABASE_URL` at that role.
4. Check it: `docker compose exec db psql -U hhd -c "delete from audit"` must fail with `audit is append-only`.

### Backups

Nightly logical backups with a 14-day rotation, kept on the VPS and copied to encrypted off-site storage that only the two data custodians can read:

```bash
# /etc/cron.d/hhd-backup
15 2 * * * hhd cd /srv/hhd && docker compose exec -T db pg_dump -U hhd -Fc hhd > /srv/backups/hhd-$(date +\%F).dump && find /srv/backups -name 'hhd-*.dump' -mtime +14 -delete
```

Restore drill, once before go-live and then monthly: `pg_restore -U hhd -d hhd_restore /srv/backups/hhd-<date>.dump`, then `hhd audit export --db postgresql+psycopg://...hhd_restore --out /tmp/a.jsonl && hhd audit validate /tmp/a.jsonl`. Backups contain post text, so they follow the same retention dates as the database and are destroyed with it.

## 4. API and environment variables

Start the API with `docker compose up -d api`. It refuses to bind a public interface with the default token.

| Variable | Value in production |
|---|---|
| `HHD_DATABASE_URL` | Set by compose to `postgresql+psycopg://hhd:...@db:5432/hhd` |
| `HHD_API_TOKEN` | `python -c "import secrets; print(secrets.token_urlsafe(32))"`; shared with the dashboard and the consumers only |
| `HHD_PSEUDONYM_SALT` | 32+ random bytes; held by the two custodians; destroyed on the key-destruction date |
| `HHD_LABELER_URL`, `HHD_LABELER_TOKEN` | `http://127.0.0.1:4100` and a random token equal to the labeler's `HHD_LABELER_TOKEN` |
| `HHD_REASONER_PROVIDER`, keys | As chosen in Phase 2 |
| `HHD_LIVE_INGEST_APPROVED` | `false` until the go-live checklist is complete |
| `HHD_ETHICS_APPROVAL_REF` | The approval reference from the ethics board |
| `HHD_APPEAL_URL` | `https://queue.example.org/appeals` or the public appeal form; written into every audit record |
| `HHD_DISCORD_TOKEN`, `HHD_DISCORD_GUILD_IDS` | From the Discord application; test server id only at first |
| `HHD_DISCORD_DRY_RUN` | `true` until the Discord checks below pass |
| `HHD_DISCORD_MOD_LOG_CHANNEL_ID` | The test server's mod-log channel |
| `HHD_DISCORD_STRICT_ACTION` | `delete` or `timeout`; the server's choice under policy section 10 |
| `HHD_RETENTION_DAYS` | `90` |

Secrets live only in `.env` on the VPS (mode 600) and in the custodians' password manager, never in the repository or in shell history.

## 5. Bluesky labeler (Skyware)

1. Create a dedicated Bluesky account for the labeler (for example `labeler.example.org` as its handle, set through a DNS TXT record). Enable email confirmation; the PLC update in the next step sends a code to that address. Do not enable two-factor sign-in until setup is done.
2. On the VPS: `cd labeler && npm ci && npm run build`, then `npm run setup`. The Skyware setup asks for the account DID or handle, the account password, the public endpoint (`https://labeler.example.org`) and the emailed PLC token. It registers the labeler service in the account's DID document and prints a signing key ([Skyware guide](https://skyware.js.org/guides/labeler/introduction/getting-started/)).
3. Fill `labeler/.env`: `LABELER_DID`, `LABELER_SIGNING_KEY`, `HHD_LABELER_TOKEN` (the same random token as the API's), `LABELER_PORT=4100`, `LABELER_HOST=127.0.0.1`, and `LABELER_IDENTIFIER` and `LABELER_PASSWORD` for the next step.
4. Publish the label definitions: `npm run declare-labels -- --print` to review them, then `npm run declare-labels`. Four values are declared, `hate-speech`, `harassment`, `pile-on` and `repeat-targeting`, each with `defaultSetting: warn`; `hide` is only ever a subscriber's own choice and no `!takedown` or other global label exists in the code (FR-25). The official client caches the service record for up to six hours, so definition changes are planned, never hot-fixed.
5. Edit the labeler account's profile: state that labels are automated and experimental, come from a university research project, can be appealed at `HHD_APPEAL_URL` and are reviewed within seven days, and give the contact address from the ethics submission.
6. Run it as a service:

```ini
# /etc/systemd/system/hhd-labeler.service
[Unit]
Description=HHD Bluesky labeler
After=network-online.target

[Service]
User=hhd
WorkingDirectory=/srv/hhd/labeler
ExecStart=/usr/bin/node dist/index.js
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

7. Verify with a test account: subscribe to the labeler in the official client, then from the VPS emit one label on a post the team owns (`curl -X POST http://127.0.0.1:4100/label -H "Authorization: Bearer $HHD_LABELER_TOKEN" -H 'content-type: application/json' -d '{"uri":"at://<team did>/app.bsky.feed.post/<rkey>","label":"harassment"}'`). The post shows a warning in the test account's client. Repeat with `"negate": true` and confirm the warning goes away (FR-26). Record the result in the decision log.
8. NFR-03 availability: add an external uptime check on `https://labeler.example.org/xrpc/com.atproto.label.queryLabels?uriPatterns=*` every five minutes and keep its weekly report.

## 6. Discord bot

1. In the Discord developer portal create an application named for the project, add a bot user and copy its token into `HHD_DISCORD_TOKEN`.
2. Under Bot, enable the **Message Content** privileged intent. It is self-serve for bots below the verification threshold ([Discord docs](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review)); leave the Presence and Server Members intents off, since the bot does not need them.
3. Create a private test server with team accounts only, a `#mod-log` channel visible to moderators, and a test channel. Invite the bot with the `bot` scope and these permissions: View Channels, Send Messages (mod-log), Read Message History, Manage Messages (for `delete`) and Moderate Members (for `timeout`).
4. Set `HHD_DISCORD_GUILD_IDS` to the test server id and `HHD_DISCORD_MOD_LOG_CHANNEL_ID` to `#mod-log`. Keep `HHD_DISCORD_DRY_RUN=true`.
5. Start it with `docker compose --profile live up -d discord` (it is subject to the same live gate as Jetstream, because Discord messages are live collection too). Post marker texts in the test channel and confirm in the logs that below-threshold decisions plan only `flag` and above-threshold ones plan `flag` then the strict action (FR-27). A message from a server not in `HHD_DISCORD_GUILD_IDS` must never reach the API (FR-04).
6. Turn dry-run off (`HHD_DISCORD_DRY_RUN=false`), restart, and repeat: the mod-log receives a flag for every flagged message, and only strict-threshold messages are deleted or the author timed out. Discord deletions cannot be undone; appeals on them are recorded and the author is told through the mod team.

## 7. Dashboard

`cd dashboard && npm ci && npm run build`, then run `npm start -- -p 3000 -H 127.0.0.1` under systemd with `HHD_API_URL=http://127.0.0.1:8000` and `HHD_API_TOKEN` in its environment. Neither variable has the `NEXT_PUBLIC_` prefix, so the token stays on the server. The proxy forwards only the queue, results, reviews, appeals, audit, stats, policy, settings and threads paths, always to `/v1`.

## 8. Scheduled jobs

| Job | Schedule | Command |
|---|---|---|
| Retention purge (posts, scores, results older than 90 days, except open appeals) | Daily 03:00 | `docker compose exec -T api hhd retention` |
| Backup | Daily 02:15 | `pg_dump` cron above |
| Audit export and validation | Weekly, Monday 06:00 | `hhd audit export --since <last Monday> --out reports/audit/<date>.jsonl && hhd audit validate reports/audit/<date>.jsonl` |
| Reviewer feedback for retraining | Weekly | `hhd training export --out data/processed/reviewer_feedback.jsonl` (prints row count and SHA-256 for the dataset manifest) |
| Ingest gap review | Weekly stand-up | `GET /v1/ingest/gaps`; every gap is logged at ERROR with its range |
| End of retention | 30 November 2027 | Destroy the pseudonym key, the database, the backups and the labeler's signing key copies; record it in the decision log |

Author deletions need no job: Jetstream delete commits are applied as they arrive (the text is removed from posts, scores, results, the training store and the thread index, and a hashed tombstone stops a replayed create), which is well inside the seven-day promise. Deletion requests that arrive through the labeler account are applied with `POST /v1/ingest/delete`.

## 9. Go-live checklist

Live ingest is enforced in code: `hhd ingest jetstream`, `hhd jetstream` and `hhd discord` exit with status 3 unless `HHD_LIVE_INGEST_APPROVED=true`, `HHD_ETHICS_APPROVAL_REF` is non-empty and `HHD_PSEUDONYM_SALT` is set to something other than a placeholder. Replay never needs the gate.

1. Ethics approval received. Its reference is written into `HHD_ETHICS_APPROVAL_REF` and into the decision log, with the approval date and any conditions.
2. The pseudonym key is generated, stored by both custodians, and set in `HHD_PSEUDONYM_SALT`. The key-destruction date is on the team calendar.
3. `python scripts/replay_day.py` passes on the release commit; `python -m pytest -q` and `ruff check` pass; the dashboard and labeler build.
4. PostgreSQL is running, the audit trigger check in section 3 fails as expected, and a backup restore has been tested.
5. TLS works on all three names; the dashboard asks for credentials; `/v1/*` answers 401 without the token.
6. Label definitions are declared with `warn` defaults and a test account saw a label appear and disappear (section 5, step 7).
7. The Discord bot passed both the dry-run and the live checks in the test server (section 6).
8. The labeler profile text and the appeal route are live, and `HHD_APPEAL_URL` points at the real appeal route.
9. Uptime monitoring for the labeler is on.
10. Then set `HHD_LIVE_INGEST_APPROVED=true` and start the consumers: `docker compose --profile live up -d ingest discord`. Watch the first hour: cursor file advancing (checkpoints every 30 seconds), band distribution close to the drill's, queue depth, no handler errors.

### Kill switch

Set `HHD_LIVE_INGEST_APPROVED=false` and run `docker compose --profile live stop ingest discord`. The API, queue and appeals keep working. To withdraw labels in bulk, resolve the affected items in the queue as no action, which negates each label; never delete labels from the labeler's database.

## 10. Replaying recorded traffic against a live deployment

`hhd ingest replay <file.jsonl> --via-api` sends a recorded file to a running API's `/v1/ingest`, which uses the same ingest service as the in-process path. Use a fresh database or expect every already-seen URI to be reported as a duplicate. Never point a replay at the live cursor file; the replay keeps its cursor in memory unless `--cursor` names a separate file.
