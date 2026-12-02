# HHD Bluesky labeler

A [Skyware](https://skyware.js.org/guides/labeler/introduction/getting-started/) labeler
service for the hate speech and harassment moderation cascade. It serves the AT Protocol
label endpoints (`com.atproto.label.queryLabels`, `com.atproto.label.subscribeLabels`,
`tools.ozone.moderation.emitEvent`) and one private route, `POST /label`, that the Python
pipeline calls to apply or negate a label.

Four label values exist, one per policy category (policy section 10): **`hate-speech`**,
**`harassment`**, **`pile-on`** and **`repeat-targeting`**. Every definition defaults to
`warn`; `hide` is only ever a subscriber's own setting. The service never deletes content and
never emits a global `!` label; a label is reversed by emitting the same value with `neg: true`.
The definitions live in `src/labels.ts` and must stay in step with `src/hhd/actions/labels.py`.

## 1. Create a labeler account

Create a dedicated Bluesky account for the labeler (for example `hhd-labels.bsky.social`).
Do not reuse a personal account. Note the handle and an app password for the setup wizard.

## 2. Run setup (once)

```sh
cd labeler
npm install
npm run setup          # same as: npx @skyware/labeler setup
```

The wizard asks for the handle, password, a PLC token (emailed to the account) and the
public URL the labeler will be reachable at (for example `https://labeler.example.org`).
It converts the account into a labeler, generates a **signing key** and prints it together
with the account **DID**. Copy both into `.env`:

```sh
cp .env.example .env
# edit LABELER_DID, LABELER_SIGNING_KEY, HHD_LABELER_TOKEN
```

The signing key exists only on the machine running the labeler. Never commit `.env`.

## 3. Declare the label values

Label definitions live in the labeler's service record. Publish them from `src/labels.ts`
(the official client caches definitions for six hours, so plan changes, do not hot-fix):

```sh
npm run build
npm run declare-labels -- --print   # review what will be published
npm run declare-labels              # needs LABELER_IDENTIFIER and LABELER_PASSWORD in .env
```

| Identifier | Severity | Blurs | Default setting | When |
|---|---|---|---|---|
| `hate-speech` | `alert` | `content` | `warn` | Hate decisions with action warn or hide |
| `harassment` | `alert` | `content` | `warn` | Harassment decisions with action warn or hide |
| `pile-on` | `inform` | `none` | `warn` | Clause R5, only after a reviewer confirms it |
| `repeat-targeting` | `inform` | `none` | `warn` | Clause R6, only after a reviewer confirms it |

Users who subscribe to the labeler can override each label (hide, warn or ignore). The server
refuses to start if a definition defaults to anything other than `warn`.

## 4. Run

```sh
npm run build          # tsc -> dist/
npm start              # node dist/index.js
```

The server listens on `LABELER_PORT` (default **4100**). `GET /health` returns
`{"ok": true, "did": "...", "labels": ["hate-speech", "harassment", "pile-on", "repeat-targeting"]}`.

## 5. How the Python API talks to it

`src/hhd/actions` contains `LabelerClient`, configured by `HHD_LABELER_URL`
(default `http://localhost:4100`) and `HHD_LABELER_TOKEN`. When a decision's action is
`warn` or `hide` it sends the category's label value:

```http
POST /label HTTP/1.1
Authorization: Bearer <HHD_LABELER_TOKEN>
Content-Type: application/json

{"uri": "at://did:plc:.../app.bsky.feed.post/3k...", "cid": "bafy...", "label": "hate-speech"}
```

Response: `{"ok": true, "id": 42}` (the label's sequence id). To reverse a label
(after a reviewer overturns a decision or an appeal succeeds) the API sends the same
body with `"negate": true`; it tracks which values are live per URI in its `label_state` table
so it negates exactly what was emitted. Errors: `401` bad token, `400` invalid body, `500`
emission failed. A failed call is logged and the label state is left unchanged; there is no
retry queue yet, so check the API log after a labeler outage.

Manual test:

```sh
curl -X POST http://localhost:4100/label \
  -H "Authorization: Bearer dev-labeler-token" \
  -H "Content-Type: application/json" \
  -d '{"uri":"at://did:plc:example/app.bsky.feed.post/abc","label":"harassment"}'
```

## 6. VPS note

Bluesky's relay must reach the labeler over HTTPS at the URL given during setup. Run it on
the VPS behind Caddy (or any TLS proxy) that forwards `https://labeler.example.org` to
`localhost:4100`, including WebSocket upgrades for `subscribeLabels`. Keep `POST /label`
reachable only from the API host (firewall or a Caddy rule), since the bearer token is the
only protection. Back up `labels.db`; it is the record of every label ever emitted.
If labels stop appearing in clients, run `npx @skyware/labeler recreate`.

The full deployment sequence, including DNS, TLS and the go-live checklist, is in
`docs/17-deployment-runbook.md`.
