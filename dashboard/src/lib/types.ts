/**
 * TypeScript mirrors of the pydantic models in `src/hhd/schemas.py`.
 * Field names must match the Python models exactly; do not rename.
 */

export const HATE3_LABELS = ["hate", "offensive", "normal"] as const;
export const HARASS_TYPES = ["insult", "threat", "identity_attack", "sexual_harassment"] as const;
export const TARGET_GROUPS = [
  "race_ethnicity",
  "religion",
  "gender",
  "sexual_orientation",
  "disability",
  "nationality_origin",
  "caste",
  "age",
  "other",
  "none",
] as const;

export type Platform = "bluesky" | "discord" | "dataset";
export type Band = "pass" | "escalate" | "auto_label";
export type Category = "hate" | "harassment" | "offensive" | "none";
export type ActionName = "none" | "warn" | "hide" | "timeout" | "delete";
export type Severity = 0 | 1 | 2 | 3;

/** ISO 8601 datetime string as serialised by pydantic. */
export type ISODateTime = string;

// Stage 1: Ingestion
export interface PostRecord {
  post_id: string;
  platform: Platform;
  author_id: string;
  text: string;
  created_at: ISODateTime;
  reply_parent?: string | null;
  reply_root?: string | null;
  parent_author_id?: string | null;
  text_norm?: string | null;
  lang?: string | null;
  uri?: string | null;
  cid?: string | null;
}

// Stage 3: Fast tier
export interface RationaleSpan {
  start: number;
  end: number;
  score: number;
}

export interface ScoreRecord {
  post_id: string;
  model_version: string;
  hate3: Record<string, number>;
  toxic: number;
  harass_type: Record<string, number>;
  target: Record<string, number>;
  severity: Record<string, number>;
  rationale: RationaleSpan[];
  latency_ms?: number | null;
}

// Stage 4: Confidence router
export interface RouterDecision {
  post_id: string;
  band: Band;
  score: number;
  threshold_low: number;
  threshold_high: number;
  target_group: string;
  reason: string;
}

// Stage 5: Policy reasoner
export interface ReasonerOutput {
  violation: boolean;
  category: Category;
  target: string[];
  severity: number;
  policy_clause: string;
  rationale: string;
  confidence: number;
  provider?: string | null;
  model?: string | null;
  policy_version?: string | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  latency_ms?: number | null;
}

// Stage 6: Harassment aggregator
export type SignalName = "pile_on" | "repeat_targeting";
export type SignalLevel = "watch" | "alert";

export interface AggregatorSignal {
  signal: SignalName;
  target_id: string;
  author_ids: string[];
  post_ids: string[];
  count: number;
  window_start: ISODateTime;
  window_end: ISODateTime;
  level: SignalLevel;
}

// Stage 7: Action and review
export interface Decision {
  action: ActionName;
  category: Category;
  target: string[];
  severity: number;
  policy_clause: string;
  confidence: number;
}

export interface ModerationResult {
  post: PostRecord;
  score: ScoreRecord;
  router: RouterDecision;
  reasoner?: ReasonerOutput | null;
  signals: AggregatorSignal[];
  system_decision: Decision;
  needs_review: boolean;
  created_at: ISODateTime;
}

export interface ReviewDecision {
  post_id: string;
  reviewer_id: string;
  decision: Decision;
  note?: string;
  decided_at?: ISODateTime;
}

export type AppealStatus = "open" | "upheld" | "overturned";

export interface Appeal {
  post_id: string;
  appellant_id: string;
  text: string;
  status: AppealStatus;
  created_at: ISODateTime;
  resolved_at?: ISODateTime | null;
  resolver_id?: string | null;
}

// Stage 8: Audit log (EU DSA Article 17 shaped)
export interface AuditGround {
  basis?: string;
  policy_clause?: string;
  policy_version?: string;
  [key: string]: unknown;
}

export interface AuditRecord {
  audit_id: string;
  post_id: string;
  platform: Platform;
  content_ref: string;
  decision: Decision;
  ground: AuditGround;
  automated: boolean;
  automated_detection: boolean;
  redress: string;
  model_version: string;
  policy_version: string;
  reviewer_id?: string | null;
  created_at: ISODateTime;
  // Article 17 statement-of-reasons fields (absent on records written before Phase 3)
  decided_by?: "fast_tier" | "policy_reasoner" | "reviewer" | "appeal_reviewer" | "system";
  restriction?: string;
  restriction_duration?: string | null;
  territorial_scope?: string;
  source?: "own_initiative" | "notice" | "appeal";
  facts?: Record<string, unknown> & { summary?: string };
  automation_detail?: Record<string, unknown>;
  redress_options?: string[];
  appeal_url?: string | null;
  timestamps?: Record<string, string>;
  supersedes?: string | null;
  prev_hash?: string | null;
  record_hash?: string | null;
}

export interface AuditValidation {
  records: number;
  valid: number;
  ok: boolean;
  invalid: { audit_id: string | null; problems: string[] }[];
  chain: { ok: boolean; checked: number; first_bad: string | null };
}

// API-only shapes (Task 8). These are not pydantic models in schemas.py;
// the client tolerates both bare arrays and `{items, total}` envelopes for lists.
// Phase 4 queue and wellbeing shapes (src/hhd/api/routes_queue.py)
export type QueueOrder = "triage" | "recent" | "interleaved";

export interface QueueItem extends ModerationResult {
  has_signal_alert?: boolean;
  signal_authors?: number;
  thread_root?: string | null;
  /** Advisory harassment-model probability for the thread; null when the model is off. */
  harassment_score?: number | null;
}

export interface ThreadEntry {
  post: PostRecord;
  system_decision?: Decision | null;
  band?: string | null;
  needs_review?: boolean | null;
  is_selected: boolean;
}

export interface ThreadView {
  root: string;
  post_id: string;
  items: ThreadEntry[];
}

export interface ReviewerSession {
  reviewer_id: string;
  active: boolean;
  session_started_at?: ISODateTime | null;
  last_activity_at?: ISODateTime | null;
  items_reviewed: number;
  minutes: number;
  sessions_today: number;
  item_cap: number;
  minute_cap: number;
  break_minutes: number;
  daily_session_cap: number;
  cap_reached: boolean;
  reasons: string[];
  break_remaining_minutes: number;
}

export interface Page<T> {
  items: T[];
  total: number;
}

/** Mirrors `Repo.stats()` in src/hhd/storage/repo.py. */
export interface Stats {
  posts?: number;
  flagged?: number;
  needs_review?: number;
  reviewed?: number;
  escalated?: number;
  auto_labelled?: number;
  passed?: number;
  escalation_rate?: number;
  overturn_rate?: number;
  open_appeals?: number;
  [key: string]: number | string | undefined;
}

export interface PolicyInfo {
  text: string;
  version: string;
}

// Mirror StrengthBody / StrengthResponse / AllowlistBody in src/hhd/api/routes_settings.py.
export type StrengthLevel = "low" | "high";

export interface StrengthSetting {
  strength: StrengthLevel;
  thresholds: { low: number; high: number; strict: number };
}

export interface AllowlistSetting {
  allowlist: string[];
}
