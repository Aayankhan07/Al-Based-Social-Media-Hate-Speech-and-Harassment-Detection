# HHD Bluesky labeler

A [Skyware](https://skyware.js.org/guides/labeler/introduction/getting-started/) labeler
service for the hate speech and harassment moderation cascade. It serves the AT Protocol
label endpoints (`com.atproto.label.queryLabels`, `com.atproto.label.subscribeLabels`,
`tools.ozone.moderation.emitEvent`) and one private route, `POST /label`, that the Python
pipeline calls to apply or negate a label.

Only two label values exist: **`warn`** and **`hide`**. The service never deletes content;
a label is reversed by emitting the same label with `neg: true`.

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

Label definitions live in the labeler's service record, so declare both values once
(the official client caches definitions for six hours, so plan changes, do not hot-fix):

```sh
npm run label:add      # same as: npx @skyware/labeler label add
```

Run it twice and answer the prompts:

| Identifier | Name | Description | Severity | Blurs | Default setting | Adult only |
|---|---|---|---|---|---|---|
| `warn` | Possible hate or harassment | Flagged by the moderation cascade; shown with a warning. | `alert` | `content` | `warn` | no |
| `hide` | Hate or harassment | Confirmed violation of the policy; hidden by default. | `alert` | `content` | `hide` | no |

Users who subscribe to the labeler can override each label (hide, warn or ignore).

## 4. Run

```sh
npm run build          # tsc -> dist/
npm start              # node dist/index.js
```

The server listens on `LABELER_PORT` (default **4100**). `GET /health` returns
`{"ok": true, "did": "...", "labels": ["warn", "hide"]}`.

## 5. How the Python API talks to it

`src/hhd/actions` contains `LabelerClient`, configured by `HHD_LABELER_URL`
(default `http://localhost:4100`) and `HHD_LABELER_TOKEN`. When a decision's action is
`warn` or `hide` it sends:

```http
POST /label HTTP/1.1
Authorization: Bearer <HHD_LABELER_TOKEN>
Content-Type: application/json

{"uri": "at://did:plc:.../app.bsky.feed.post/3k...", "cid": "bafy...", "label": "warn", "negate": false}
```

Response: `{"ok": true, "id": 42}` (the label's sequence id). To reverse a label
(for example after a reviewer overturns a decision or an appeal is upheld) send the same
body with `"negate": true`. Errors: `401` bad token, `400` invalid body, `500` emission failed.
The Python side keeps failed calls in `pending_actions` and retries with backoff when this
service is unreachable.

Manual test:

```sh
curl -X POST http://localhost:4100/label \
  -H "Authorization: Bearer dev-labeler-token" \
  -H "Content-Type: application/json" \
  -d '{"uri":"at://did:plc:example/app.bsky.feed.post/abc","label":"warn"}'
```

## 6. VPS note

Bluesky's relay must reach the labeler over HTTPS at the URL given during setup. Run it on
the VPS behind Caddy (or any TLS proxy) that forwards `https://labeler.example.org` to
`localhost:4100`, including WebSocket upgrades for `subscribeLabels`. Keep `POST /label`
reachable only from the API host (firewall or a Caddy rule), since the bearer token is the
only protection. Back up `labels.db`; it is the record of every label ever emitted.
If labels stop appearing in clients, run `npx @skyware/labeler recreate`.
