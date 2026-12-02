# HHD moderation dashboard

Next.js 15 (App Router, TypeScript, plain CSS modules) front end for the moderator
workflow of the hate speech and harassment cascade. It talks only to the FastAPI service
(`hhd api`, Task 8); it has no database access of its own.

## Install

```sh
cd dashboard
npm install
```

## Environment

Copy `.env.example` to `.env.local` and adjust:

| Variable | Meaning |
|---|---|
| `HHD_API_URL` | Base URL of the API, default `http://localhost:8000` (server-side only) |
| `HHD_API_TOKEN` | Bearer token; must equal the API's `HHD_API_TOKEN` (server-side only) |

The browser never talks to the API directly: it calls `/api/hhd/*` on the dashboard, and the
route handler in `src/app/api/hhd/[...path]/route.ts` forwards the request with the token
attached, so the token is not in the browser bundle. The dashboard has no login yet, so anyone
who can open it can act as a moderator: keep it on localhost, or put it behind an
authenticating reverse proxy (e.g. Caddy with session login) in deployment.

## Run

```sh
npm run dev        # http://localhost:3000, hot reload
npm run build      # production build (must pass)
npm start          # serve the production build
npm run lint       # eslint
```

Seed the API with demo posts first (`python scripts/seed_demo.py`) so the queue has data.

## Pages

| Route | What it does |
|---|---|
| `/` | Review queue. List on the left, detail on the right: post text with rationale spans highlighted, cited policy clause, confidence, severity, band and thresholds, fast-tier probabilities, aggregator signal badges (`pile_on`, `repeat_targeting` with `watch`/`alert` level), reasoner rationale. |
| `/appeals` | Open appeals with Uphold / Overturn buttons (filter by status). |
| `/audit` | Paginated DSA Article 17 audit log: decision, ground.policy_clause, automated, reviewer, model and policy versions. |
| `/stats` | Cards for counts, escalation rate, overturn rate, open appeals (plus any extra numeric fields the API returns). |
| `/settings` | Strength knob (Low/High), keyword allow-list, policy text and version. |

The reviewer id in the header is stored in `localStorage` (`hhd.reviewer_id`) and sent as
`reviewer_id` on every review and appeal resolution.

## Keyboard shortcuts (queue)

| Key | Action |
|---|---|
| `j` / `↓` | Next item |
| `k` / `↑` | Previous item |
| `a` | Approve the system decision as-is |
| `r` | Reject: record `action: none, category: none` |
| `w` | Record `warn` (keeps the system's category, target and clause; falls back to the reasoner's) |
| `h` | Record `hide` |
| `n` | Focus the note field |
| `Esc` | Leave a text field so shortcuts work again |

Every decision posts a `ReviewDecision` to `POST /reviews`, removes the item from the list
and moves the selection to the next item.

## API shapes

Types in `src/lib/types.ts` mirror `src/hhd/schemas.py` field for field. List endpoints
(`/queue`, `/appeals`, `/audit`) may return either a bare JSON array or
`{"items": [...], "total": n}`; `src/lib/api.ts` normalises both. Settings endpoints use
`{"level": "Low" | "High"}` and `{"words": [...]}`; `/policy` returns `{"text", "version"}`.
