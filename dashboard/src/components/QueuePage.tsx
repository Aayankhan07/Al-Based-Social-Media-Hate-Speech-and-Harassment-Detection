"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { errorMessage, getQueue, postReview } from "@/lib/api";
import { formatDate, pct, useReviewerId } from "@/lib/reviewer";
import type { ActionName, Decision, ModerationResult, QueueItem, QueueOrder, SignalName } from "@/lib/types";
import DecisionBadge from "./DecisionBadge";
import HighlightedText from "./HighlightedText";
import SessionBar from "./SessionBar";
import SignalBadges from "./SignalBadges";
import SoftText from "./SoftText";
import ThreadPanel from "./ThreadPanel";
import styles from "./QueuePage.module.css";

const PAGE_SIZE = 50;
const SOFTEN_KEY = "hhd.soften";

/** Content-softening preference, kept per browser (a convenience, not a record). */
function useSoften(): [boolean, (v: boolean) => void] {
  const [soften, setSoften] = useState(false);
  useEffect(() => {
    try {
      setSoften(window.localStorage.getItem(SOFTEN_KEY) === "1");
    } catch {
      /* storage unavailable */
    }
  }, []);
  const update = useCallback((v: boolean) => {
    setSoften(v);
    try {
      window.localStorage.setItem(SOFTEN_KEY, v ? "1" : "0");
    } catch {
      /* ignore */
    }
  }, []);
  return [soften, update];
}

type Verdict = "approve" | "reject" | "warn" | "hide";

function buildDecision(item: ModerationResult, verdict: Verdict): Decision {
  const sys = item.system_decision;
  if (verdict === "approve") return { ...sys };
  if (verdict === "reject") {
    return { action: "none", category: "none", target: [], severity: 0, policy_clause: "none", confidence: 1.0 };
  }
  const action: ActionName = verdict;
  const reasoner = item.reasoner ?? null;
  const category = sys.category !== "none" ? sys.category : reasoner?.category && reasoner.category !== "none" ? reasoner.category : "offensive";
  const policy_clause = sys.policy_clause !== "none" ? sys.policy_clause : (reasoner?.policy_clause ?? "none");
  const target = sys.target.length ? sys.target : (reasoner?.target ?? []);
  const severity = Math.max(sys.severity, reasoner?.severity ?? 0, verdict === "hide" ? 2 : 1);
  return { action, category, target, severity, policy_clause, confidence: 1.0 };
}

function isTypingTarget(el: EventTarget | null): boolean {
  if (!(el instanceof HTMLElement)) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

function topEntry(map: Record<string, number>): [string, number] | null {
  const entries = Object.entries(map ?? {});
  if (entries.length === 0) return null;
  return entries.reduce((a, b) => (b[1] > a[1] ? b : a));
}

export default function QueuePage() {
  const [items, setItems] = useState<QueueItem[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [minSeverity, setMinSeverity] = useState<number | undefined>(undefined);
  const [order, setOrder] = useState<QueueOrder>("interleaved");
  const [signal, setSignal] = useState<SignalName | undefined>(undefined);
  const [soften, setSoften] = useSoften();
  const [reveal, setReveal] = useState(0);
  const [blocked, setBlocked] = useState(false);
  const [sessionTick, setSessionTick] = useState(0);
  const [selected, setSelected] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [reviewerId] = useReviewerId();
  const noteRef = useRef<HTMLTextAreaElement>(null);
  const listRef = useRef<HTMLUListElement>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const page = await getQueue(PAGE_SIZE, offset, minSeverity, order, signal);
      setItems(page.items);
      setTotal(page.total);
      setSelected(0);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [offset, minSeverity, order, signal]);

  useEffect(() => {
    void load();
  }, [load]);

  const current = items[selected] ?? null;

  useEffect(() => {
    setNote("");
    const el = listRef.current?.querySelector<HTMLElement>(`[data-index="${selected}"]`);
    el?.scrollIntoView({ block: "nearest" });
  }, [selected, current?.post.post_id]);

  const decide = useCallback(
    async (verdict: Verdict) => {
      if (!current || submitting) return;
      if (blocked) {
        setError("A break is due: decisions are paused until the session caps reset.");
        return;
      }
      if (!reviewerId.trim()) {
        setError("Set a reviewer id in the header before deciding.");
        return;
      }
      setSubmitting(true);
      setError(null);
      try {
        await postReview({
          post_id: current.post.post_id,
          reviewer_id: reviewerId.trim(),
          decision: buildDecision(current, verdict),
          note,
          decided_at: new Date().toISOString(),
        });
        setNotice(`${verdict} recorded for ${current.post.post_id}`);
        setItems((prev) => prev.filter((_, i) => i !== selected));
        setTotal((t) => Math.max(0, t - 1));
        setSelected((s) => Math.min(s, Math.max(0, items.length - 2)));
        setNote("");
        setSessionTick((t) => t + 1);
      } catch (err) {
        setError(errorMessage(err));
      } finally {
        setSubmitting(false);
      }
    },
    [current, submitting, reviewerId, note, selected, items.length, blocked],
  );

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (isTypingTarget(e.target)) {
        if (e.key === "Escape") (e.target as HTMLElement).blur();
        return;
      }
      switch (e.key) {
        case "j":
        case "ArrowDown":
          e.preventDefault();
          setSelected((s) => Math.min(s + 1, Math.max(0, items.length - 1)));
          break;
        case "k":
        case "ArrowUp":
          e.preventDefault();
          setSelected((s) => Math.max(s - 1, 0));
          break;
        case "a":
          void decide("approve");
          break;
        case "r":
          void decide("reject");
          break;
        case "w":
          void decide("warn");
          break;
        case "h":
          void decide("hide");
          break;
        case "n":
          e.preventDefault();
          noteRef.current?.focus();
          break;
        case "v":
          setReveal((r) => r + 1);
          break;
        default:
          return;
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [items.length, decide]);

  const score = current?.score;
  const topHate = useMemo(() => (score ? topEntry(score.hate3) : null), [score]);
  const topHarass = useMemo(() => (score ? topEntry(score.harass_type) : null), [score]);
  const topTarget = useMemo(() => (score ? topEntry(score.target) : null), [score]);
  const topSeverity = useMemo(() => (score ? topEntry(score.severity) : null), [score]);

  const clause = current ? (current.reasoner?.policy_clause ?? current.system_decision.policy_clause) : "none";
  const confidence = current ? (current.reasoner?.confidence ?? current.system_decision.confidence) : 0;
  const severity = current ? (current.reasoner?.severity ?? current.system_decision.severity) : 0;

  return (
    <div className={styles.page}>
      <div className={styles.toolbar}>
        <h1>Review queue</h1>
        <label>
          Min severity{" "}
          <select
            value={minSeverity ?? ""}
            onChange={(e) => {
              setOffset(0);
              setMinSeverity(e.target.value === "" ? undefined : Number(e.target.value));
            }}
          >
            <option value="">any</option>
            <option value="1">1+</option>
            <option value="2">2+</option>
            <option value="3">3</option>
          </select>
        </label>
        <label>
          Order{" "}
          <select
            value={order}
            onChange={(e) => {
              setOffset(0);
              setOrder(e.target.value as QueueOrder);
            }}
          >
            <option value="interleaved">interleaved (2 high, 1 lower)</option>
            <option value="triage">triage</option>
            <option value="recent">most recent</option>
          </select>
        </label>
        <label>
          Signal{" "}
          <select
            value={signal ?? ""}
            onChange={(e) => {
              setOffset(0);
              setSignal(e.target.value === "" ? undefined : (e.target.value as SignalName));
            }}
          >
            <option value="">any</option>
            <option value="pile_on">pile_on</option>
            <option value="repeat_targeting">repeat_targeting</option>
          </select>
        </label>
        <label>
          <input type="checkbox" checked={soften} onChange={(e) => setSoften(e.target.checked)} /> Soften content
        </label>
        <span className="muted">
          {loading ? "loading…" : `${items.length} of ${total} items`}
        </span>
        <button type="button" onClick={() => void load()} disabled={loading}>
          Refresh
        </button>
        <span className={styles.pager}>
          <button type="button" onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))} disabled={offset === 0 || loading}>
            Previous
          </button>
          <button type="button" onClick={() => setOffset((o) => o + PAGE_SIZE)} disabled={offset + PAGE_SIZE >= total || loading}>
            Next
          </button>
        </span>
      </div>

      <SessionBar reviewerId={reviewerId.trim()} refreshKey={sessionTick} onBlockedChange={setBlocked} />

      <p className={`${styles.help} muted`}>
        Keys: <kbd>j</kbd>/<kbd>k</kbd> move, <kbd>a</kbd> approve system decision, <kbd>r</kbd> reject (no action), <kbd>w</kbd> warn,{" "}
        <kbd>h</kbd> hide, <kbd>v</kbd> show softened text, <kbd>n</kbd> note, <kbd>Esc</kbd> leave a field.
      </p>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {notice && !error && (
        <p className="notice" role="status">
          {notice}
        </p>
      )}

      <div className={styles.split}>
        <ul className={styles.list} ref={listRef} aria-label="Queue items">
          {items.length === 0 && !loading && <li className={`${styles.empty} muted`}>Queue is empty.</li>}
          {items.map((it, i) => (
            <li key={it.post.post_id} data-index={i}>
              <button
                type="button"
                className={`${styles.item} ${i === selected ? styles.selected : ""}`}
                onClick={() => setSelected(i)}
                aria-current={i === selected ? "true" : undefined}
                aria-label={`Post ${it.post.post_id}, band ${it.router.band}, action ${it.system_decision.action}`}
              >
                <span className={styles.itemHead}>
                  <span className={`badge band-${it.router.band}`}>{it.router.band}</span>
                  <DecisionBadge decision={it.system_decision} />
                  <span className="muted">{it.post.platform}</span>
                </span>
                <span className={styles.itemText}>{soften ? "Softened text (select to review)" : it.post.text}</span>
                <span className={styles.itemMeta}>
                  <span className="muted">{formatDate(it.created_at)}</span>
                  <SignalBadges signals={it.signals} />
                </span>
              </button>
            </li>
          ))}
        </ul>

        <section className={styles.detail} aria-live="polite" aria-label="Selected post">
          {!current ? (
            <p className="muted">Select an item to review.</p>
          ) : (
            <>
              <div className={styles.detailHead}>
                <h2 className="mono">{current.post.post_id}</h2>
                <span className={`badge band-${current.router.band}`}>{current.router.band}</span>
                <DecisionBadge decision={current.system_decision} />
                <SignalBadges signals={current.signals} />
              </div>

              {/* Rationale spans index the text the fast tier scored: the normalised text when present. */}
              <SoftText soften={soften} revealKey={current.post.post_id} revealSignal={reveal}>
                <p className={styles.postText}>
                  <HighlightedText text={current.post.text_norm ?? current.post.text} spans={current.score.rationale} />
                </p>
                {current.post.text_norm && current.post.text_norm !== current.post.text ? (
                  <p className={`${styles.postMeta} muted`}>
                    Original: <span>{current.post.text}</span>
                  </p>
                ) : null}
              </SoftText>
              <p className={`${styles.postMeta} muted`}>
                {current.post.platform} · author <code>{current.post.author_id}</code>
                {current.post.lang ? ` · ${current.post.lang}` : ""}
                {current.post.reply_parent ? " · reply" : ""} · {formatDate(current.post.created_at)}
                {current.post.uri ? (
                  <>
                    {" "}
                    · <code>{current.post.uri}</code>
                  </>
                ) : null}
              </p>

              <dl className={styles.facts}>
                <dt>Policy clause</dt>
                <dd>
                  <strong>{clause}</strong>
                  {current.reasoner?.policy_version ? <span className="muted"> (policy {current.reasoner.policy_version})</span> : null}
                </dd>
                <dt>Confidence</dt>
                <dd>{pct(confidence)}</dd>
                {current.signals.length ? (
                  <>
                    <dt>Harassment signals</dt>
                    <dd>
                      {current.signals.map((s) => `${s.signal} (${s.level}, ${s.author_ids.length} authors)`).join("; ")}
                      {current.harassment_score !== null && current.harassment_score !== undefined ? (
                        <span className="muted"> · thread model {pct(current.harassment_score)}</span>
                      ) : null}
                    </dd>
                  </>
                ) : current.harassment_score !== null && current.harassment_score !== undefined ? (
                  <>
                    <dt>Thread model</dt>
                    <dd>{pct(current.harassment_score)}</dd>
                  </>
                ) : null}
                <dt>Severity</dt>
                <dd>
                  {severity}
                  {topSeverity ? <span className="muted"> (fast tier: {topSeverity[0]} at {pct(topSeverity[1])})</span> : null}
                </dd>
                <dt>Band</dt>
                <dd>
                  {current.router.band} · score {current.router.score.toFixed(3)} (low {current.router.threshold_low}, high{" "}
                  {current.router.threshold_high})
                  {current.router.reason ? <span className="muted"> · {current.router.reason}</span> : null}
                </dd>
                <dt>Fast tier</dt>
                <dd>
                  {topHate ? `${topHate[0]} ${pct(topHate[1])}` : "n/a"} · toxic {pct(current.score.toxic)}
                  {topHarass ? ` · ${topHarass[0]} ${pct(topHarass[1])}` : ""}
                  {topTarget ? ` · target ${topTarget[0]} ${pct(topTarget[1])}` : ""}
                  <span className="muted"> · {current.score.model_version}</span>
                </dd>
                <dt>System decision</dt>
                <dd>
                  {current.system_decision.action} · {current.system_decision.category} · severity {current.system_decision.severity} · clause{" "}
                  {current.system_decision.policy_clause}
                  {current.system_decision.target.length ? ` · target ${current.system_decision.target.join(", ")}` : ""}
                </dd>
                {current.reasoner ? (
                  <>
                    <dt>Reasoner</dt>
                    <dd>
                      {current.reasoner.violation ? "violation" : "no violation"} · {current.reasoner.category} · severity {current.reasoner.severity}
                      {current.reasoner.target.length ? ` · ${current.reasoner.target.join(", ")}` : ""}
                      <span className="muted">
                        {" "}
                        · {current.reasoner.provider ?? "?"}/{current.reasoner.model ?? "?"}
                      </span>
                      <blockquote className={styles.rationale}>{current.reasoner.rationale}</blockquote>
                    </dd>
                  </>
                ) : null}
              </dl>

              {current.signals.length ? <ThreadPanel postId={current.post.post_id} soften={soften} /> : null}

              <label className={styles.noteLabel}>
                Note (optional)
                <textarea
                  ref={noteRef}
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  rows={2}
                  placeholder="Reason for the decision; stored with the review."
                />
              </label>

              <div className={styles.actions} role="group" aria-label="Decision">
                <button type="button" className="primary" onClick={() => void decide("approve")} disabled={submitting || blocked}>
                  Approve system decision <kbd>a</kbd>
                </button>
                <button type="button" onClick={() => void decide("reject")} disabled={submitting || blocked}>
                  Reject (no action) <kbd>r</kbd>
                </button>
                <button type="button" onClick={() => void decide("warn")} disabled={submitting || blocked}>
                  Warn <kbd>w</kbd>
                </button>
                <button type="button" className="danger" onClick={() => void decide("hide")} disabled={submitting || blocked}>
                  Hide <kbd>h</kbd>
                </button>
              </div>
              {!reviewerId && <p className="muted">Enter a reviewer id in the header to enable decisions.</p>}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
