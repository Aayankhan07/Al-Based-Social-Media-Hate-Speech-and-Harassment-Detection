/**
 * Typed fetch client for the HHD FastAPI service (Task 8).
 * Calls go to the dashboard's own `/api/hhd/*` route handler, which adds the bearer
 * token server-side, so the token is never shipped to the browser.
 */
import type {
  AllowlistSetting,
  Appeal,
  AppealStatus,
  AuditRecord,
  AuditValidation,
  ModerationResult,
  Page,
  PolicyInfo,
  QueueItem,
  QueueOrder,
  ReviewerSession,
  SignalName,
  ThreadView,
  ReviewDecision,
  Stats,
  StrengthLevel,
  StrengthSetting,
} from "./types";

export const API_URL = "/api/hhd";

export class ApiError extends Error {
  status: number;
  body: string;
  constructor(status: number, body: string, path: string) {
    super(`${status} ${path}: ${body.slice(0, 200) || "request failed"}`);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...(init.headers as Record<string, string> | undefined),
  };
  if (init.body !== undefined) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers, cache: "no-store" });
  } catch (err) {
    throw new ApiError(0, `cannot reach ${API_URL} (${(err as Error).message})`, path);
  }
  if (!res.ok) {
    throw new ApiError(res.status, await res.text(), path);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : "";
}

/** Accept either a bare array or an `{items, total}` envelope. */
function toPage<T>(raw: unknown): Page<T> {
  if (Array.isArray(raw)) return { items: raw as T[], total: raw.length };
  const obj = (raw ?? {}) as { items?: T[]; results?: T[]; total?: number; count?: number };
  const items = obj.items ?? obj.results ?? [];
  return { items, total: obj.total ?? obj.count ?? items.length };
}

export async function getQueue(
  limit = 50,
  offset = 0,
  minSeverity?: number,
  order: QueueOrder = "interleaved",
  signal?: SignalName,
): Promise<Page<QueueItem>> {
  const path = `/queue${qs({ limit, offset, min_severity: minSeverity, order, signal })}`;
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { headers: { Accept: "application/json" }, cache: "no-store" });
  } catch (err) {
    throw new ApiError(0, `cannot reach ${API_URL} (${(err as Error).message})`, path);
  }
  if (!res.ok) throw new ApiError(res.status, await res.text(), path);
  const page = toPage<QueueItem>(await res.json());
  const total = Number(res.headers.get("x-total-count"));
  return Number.isFinite(total) && res.headers.has("x-total-count") ? { ...page, total } : page;
}

export function getThread(postId: string): Promise<ThreadView> {
  return request<ThreadView>(`/results/${encodeURIComponent(postId)}/thread`);
}

export function getSession(reviewerId: string): Promise<ReviewerSession> {
  return request<ReviewerSession>(`/reviewers/${encodeURIComponent(reviewerId)}/session`);
}

export function startSession(reviewerId: string): Promise<ReviewerSession> {
  return request<ReviewerSession>(`/reviewers/${encodeURIComponent(reviewerId)}/session`, { method: "POST" });
}

export function getResult(postId: string): Promise<ModerationResult> {
  return request<ModerationResult>(`/results/${encodeURIComponent(postId)}`);
}

export function postReview(review: ReviewDecision): Promise<unknown> {
  return request<unknown>("/reviews", { method: "POST", body: JSON.stringify(review) });
}

export async function getAppeals(status?: AppealStatus): Promise<Page<Appeal>> {
  return toPage<Appeal>(await request<unknown>(`/appeals${qs({ status })}`));
}

export function resolveAppeal(postId: string, status: Exclude<AppealStatus, "open">, resolverId: string): Promise<Appeal> {
  return request<Appeal>(`/appeals/${encodeURIComponent(postId)}/resolve`, {
    method: "POST",
    body: JSON.stringify({ status, resolver_id: resolverId }),
  });
}

export async function getAudit(limit = 50, offset = 0): Promise<Page<AuditRecord>> {
  return toPage<AuditRecord>(await request<unknown>(`/audit${qs({ limit, offset })}`));
}

/** Same-origin download URL for the Article 17 export (the proxy adds the token). */
export function auditExportUrl(format: "jsonl" | "csv", since?: string): string {
  return `${API_URL}/audit/export${qs({ format, since })}`;
}

export function validateAudit(): Promise<AuditValidation> {
  return request<AuditValidation>("/audit/validate");
}

export function getStats(): Promise<Stats> {
  return request<Stats>("/stats");
}

export function getPolicy(): Promise<PolicyInfo> {
  return request<PolicyInfo>("/policy");
}

export function getStrength(): Promise<StrengthSetting> {
  return request<StrengthSetting>("/settings/strength");
}

export function putStrength(level: StrengthLevel): Promise<StrengthSetting> {
  return request<StrengthSetting>("/settings/strength", { method: "PUT", body: JSON.stringify({ strength: level }) });
}

export function getAllowlist(): Promise<AllowlistSetting> {
  return request<AllowlistSetting>("/settings/allowlist");
}

export function putAllowlist(words: string[]): Promise<AllowlistSetting> {
  return request<AllowlistSetting>("/settings/allowlist", { method: "PUT", body: JSON.stringify({ allowlist: words }) });
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}
