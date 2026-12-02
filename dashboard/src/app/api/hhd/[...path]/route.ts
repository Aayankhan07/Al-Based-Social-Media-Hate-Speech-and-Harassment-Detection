/**
 * Server-side proxy to the HHD FastAPI service.
 *
 * The browser calls `/api/hhd/<path>` on the dashboard's own origin; this handler
 * forwards the request to `HHD_API_URL` and adds `Authorization: Bearer HHD_API_TOKEN`.
 * Neither variable has the `NEXT_PUBLIC_` prefix, so the token never reaches the
 * browser bundle. Only the API paths the dashboard uses are forwarded.
 */
import { type NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";

const API_URL = (process.env.HHD_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");
const API_TOKEN = process.env.HHD_API_TOKEN ?? "";

const PREFIX = "/api/hhd/";
const ALLOWED_PREFIXES = ["queue", "results", "reviews", "appeals", "audit", "stats", "policy", "settings", "threads", "reviewers"];
// Every forwarded call goes to the versioned API.
const API_VERSION = "v1";

/**
 * Uses the raw (still percent-encoded) pathname rather than the decoded catch-all
 * params, because Bluesky post ids are at:// URIs whose encoded "/" must reach the
 * API as %2F inside one path segment.
 */
function upstreamPath(req: NextRequest): string | null {
  const raw = req.nextUrl.pathname;
  if (!raw.startsWith(PREFIX)) return null;
  const rest = raw.slice(PREFIX.length);
  const segments = rest.split("/");
  if (!segments.length || !ALLOWED_PREFIXES.includes(segments[0])) return null;
  for (const seg of segments) {
    let decoded: string;
    try {
      decoded = decodeURIComponent(seg);
    } catch {
      return null;
    }
    if (seg === "" || decoded === "." || decoded === "..") return null;
  }
  return rest;
}

async function forward(req: NextRequest): Promise<NextResponse> {
  if (!API_TOKEN) {
    return NextResponse.json({ detail: "dashboard is missing HHD_API_TOKEN (server env)" }, { status: 500 });
  }
  const path = upstreamPath(req);
  if (path === null) {
    return NextResponse.json({ detail: "not found" }, { status: 404 });
  }
  const target = `${API_URL}/${API_VERSION}/${path}${req.nextUrl.search}`;
  const headers: Record<string, string> = { Accept: "application/json", Authorization: `Bearer ${API_TOKEN}` };
  const contentType = req.headers.get("content-type");
  if (contentType) headers["Content-Type"] = contentType;

  let upstream: Response;
  try {
    upstream = await fetch(target, {
      method: req.method,
      headers,
      body: req.method === "GET" || req.method === "HEAD" ? undefined : await req.text(),
      cache: "no-store",
    });
  } catch (err) {
    return NextResponse.json({ detail: `cannot reach API at ${API_URL} (${(err as Error).message})` }, { status: 502 });
  }
  const body = upstream.status === 204 ? null : await upstream.text();
  const outHeaders: Record<string, string> = { "Content-Type": upstream.headers.get("content-type") ?? "application/json" };
  const total = upstream.headers.get("x-total-count");
  if (total !== null) outHeaders["X-Total-Count"] = total;
  return new NextResponse(body, { status: upstream.status, headers: outHeaders });
}

export const GET = forward;
export const POST = forward;
export const PUT = forward;
