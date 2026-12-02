/**
 * HHD Bluesky labeler.
 *
 * Wraps a Skyware `LabelerServer` (which serves the AT Protocol label XRPC
 * endpoints) and adds one private route, `POST /label`, that the Python
 * `LabelerClient` in `src/hhd/actions` calls to emit or negate a label.
 *
 * Label values are the policy categories declared in labels.ts (`hate-speech`,
 * `harassment`, `pile-on`, `repeat-targeting`), each with `defaultSetting: warn`.
 * `hide` is only ever a subscriber's own choice. A withdrawn label is negated
 * (`neg: true`); nothing is ever deleted and no global `!` label is ever emitted.
 */
import "dotenv/config";
import { createHash, timingSafeEqual } from "node:crypto";
import { LabelerServer } from "@skyware/labeler";
import { LABEL_VALUES, assertSafeDefinitions } from "./labels.js";

type LabelValue = string;
assertSafeDefinitions();

interface LabelRequestBody {
  uri: string;
  cid?: string;
  label: LabelValue;
  negate?: boolean;
}

function requireEnv(name: string): string {
  const value = process.env[name];
  if (!value) {
    console.error(`Missing required environment variable ${name}. See .env.example.`);
    process.exit(1);
  }
  return value;
}

const did = requireEnv("LABELER_DID");
const signingKey = requireEnv("LABELER_SIGNING_KEY");
const hhdToken = requireEnv("HHD_LABELER_TOKEN");
const port = Number.parseInt(process.env.LABELER_PORT ?? "4100", 10);
const dbPath = process.env.LABELER_DB_PATH ?? "labels.db";

if (!Number.isInteger(port) || port <= 0) {
  console.error(`LABELER_PORT must be a positive integer, got ${process.env.LABELER_PORT}`);
  process.exit(1);
}

const server = new LabelerServer({ did, signingKey, dbPath });

function isLabelValue(value: unknown): value is LabelValue {
  return typeof value === "string" && LABEL_VALUES.includes(value);
}

type Validation = { ok: true; data: LabelRequestBody } | { ok: false; error: string };

function validateBody(body: unknown): Validation {
  if (typeof body !== "object" || body === null) {
    return { ok: false, error: "body must be a JSON object" };
  }
  const b = body as Record<string, unknown>;
  if (typeof b.uri !== "string" || !(b.uri.startsWith("at://") || b.uri.startsWith("did:"))) {
    return { ok: false, error: "uri must be an at:// URI or a did:" };
  }
  if (b.cid !== undefined && typeof b.cid !== "string") {
    return { ok: false, error: "cid must be a string when present" };
  }
  if (!isLabelValue(b.label)) {
    return { ok: false, error: `label must be one of ${LABEL_VALUES.join(", ")}` };
  }
  if (b.negate !== undefined && typeof b.negate !== "boolean") {
    return { ok: false, error: "negate must be a boolean when present" };
  }
  return {
    ok: true,
    data: {
      uri: b.uri,
      cid: b.cid as string | undefined,
      label: b.label,
      negate: b.negate as boolean | undefined,
    },
  };
}

function isAuthorized(header: string | undefined): boolean {
  if (!header) return false;
  const [scheme, token] = header.split(" ", 2);
  if (scheme !== "Bearer" || !token) return false;
  // Compare fixed-length digests so the check takes the same time for any token.
  const given = createHash("sha256").update(token).digest();
  const expected = createHash("sha256").update(hhdToken).digest();
  return timingSafeEqual(given, expected);
}

// `LabelerServer.app` is the underlying Fastify instance; adding a route to it
// keeps everything on one port (LABELER_PORT).
server.app.post("/label", async (request, reply) => {
  if (!isAuthorized(request.headers.authorization)) {
    return reply.code(401).send({ ok: false, error: "unauthorized" });
  }
  const parsed = validateBody(request.body);
  if (!parsed.ok) {
    return reply.code(400).send({ ok: false, error: parsed.error });
  }
  const { uri, cid, label, negate } = parsed.data;
  try {
    const saved = await server.createLabel({ uri, cid, val: label, neg: !!negate });
    console.log(
      `${negate ? "negated" : "applied"} ${label} on ${uri}${cid ? `#${cid}` : ""} (id ${saved.id})`,
    );
    return reply.code(200).send({ ok: true, id: saved.id });
  } catch (err) {
    console.error("createLabel failed", err);
    return reply.code(500).send({ ok: false, error: "label emission failed" });
  }
});

server.app.get("/health", async () => ({ ok: true, did, labels: LABEL_VALUES }));

server.start({ port, host: process.env.LABELER_HOST ?? "0.0.0.0" }, (error, address) => {
  if (error) {
    console.error("Failed to start labeler", error);
    process.exit(1);
  }
  console.log(`HHD labeler ${did} listening on ${address} (labels: ${LABEL_VALUES.join(", ")})`);
});

function shutdown(): void {
  server.close(() => process.exit(0));
}
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
