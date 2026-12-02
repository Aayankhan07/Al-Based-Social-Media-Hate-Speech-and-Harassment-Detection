"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { errorMessage, getSession, startSession } from "@/lib/api";
import type { ReviewerSession } from "@/lib/types";
import styles from "./Wellbeing.module.css";

interface Props {
  reviewerId: string;
  /** Bump after each decision so the counts refresh at once. */
  refreshKey: number;
  /** Called with true while a break is due; the queue disables decisions. */
  onBlockedChange: (blocked: boolean) => void;
}

const POLL_MS = 30_000;

const REASON_TEXT: Record<string, string> = {
  item_cap: "you have reviewed the session maximum of items",
  minute_cap: "this session has reached its time limit",
  daily_session_cap: "you have used today's sessions",
};

/**
 * Session timer and break prompt for the wellbeing caps (NFR-12; annotation guidelines and
 * ethics section 10): at most 45 minutes and 150 items a session, then a 15-minute break,
 * and at most two sessions a day. The server derives the session from recorded activity,
 * so the caps hold across tabs and page reloads.
 */
export default function SessionBar({ reviewerId, refreshKey, onBlockedChange }: Props) {
  const [session, setSession] = useState<ReviewerSession | null>(null);
  const [fetchedAt, setFetchedAt] = useState(Date.now());
  const [now, setNow] = useState(Date.now());
  const [error, setError] = useState<string | null>(null);
  const started = useRef<string | null>(null);

  const apply = useCallback((s: ReviewerSession) => {
    setSession(s);
    setFetchedAt(Date.now());
    setError(null);
  }, []);

  const refresh = useCallback(async () => {
    if (!reviewerId) return;
    try {
      apply(await getSession(reviewerId));
    } catch (err) {
      setError(errorMessage(err));
    }
  }, [reviewerId, apply]);

  useEffect(() => {
    if (!reviewerId || started.current === reviewerId) return;
    started.current = reviewerId;
    startSession(reviewerId)
      .then(apply)
      .catch((err) => setError(errorMessage(err)));
  }, [reviewerId, apply]);

  useEffect(() => {
    if (refreshKey > 0) void refresh();
  }, [refreshKey, refresh]);

  useEffect(() => {
    const poll = window.setInterval(() => void refresh(), POLL_MS);
    const tick = window.setInterval(() => setNow(Date.now()), 1_000);
    return () => {
      window.clearInterval(poll);
      window.clearInterval(tick);
    };
  }, [refresh]);

  const elapsed = (now - fetchedAt) / 60_000;
  const minutes = session?.active ? session.minutes + elapsed : 0;
  const breakLeft = session ? Math.max(0, session.break_remaining_minutes - elapsed) : 0;
  const blocked = Boolean(session?.cap_reached) && (breakLeft > 0 || !session?.active);

  useEffect(() => {
    onBlockedChange(blocked);
  }, [blocked, onBlockedChange]);

  useEffect(() => {
    // Once the break has run out, ask the server whether a new session may start.
    // At most one check every 5 seconds, so clock skew cannot cause a request loop.
    if (session?.cap_reached && session.active && breakLeft === 0 && now - fetchedAt > 5_000) void refresh();
  }, [session, breakLeft, now, fetchedAt, refresh]);

  if (!reviewerId) return null;
  const minuteCap = session?.minute_cap ?? 45;
  const itemCap = session?.item_cap ?? 150;
  const items = session?.items_reviewed ?? 0;
  const nearCap = minutes >= minuteCap - 5 || items >= itemCap - 10;

  return (
    <div className={styles.sessionWrap}>
      <p className={`${styles.session} ${nearCap ? styles.sessionNear : ""}`} role="status" aria-live="polite">
        <strong>Session</strong> <span aria-label={`${Math.floor(minutes)} of ${minuteCap} minutes`}>{Math.floor(minutes)} / {minuteCap} min</span>
        {" · "}
        <span aria-label={`${items} of ${itemCap} items`}>
          {items} / {itemCap} items
        </span>
        {session ? (
          <span className="muted">
            {" · "}session {Math.max(1, session.sessions_today)} of {session.daily_session_cap} today
          </span>
        ) : null}
        {error ? <span className="error"> · session status unavailable ({error})</span> : null}
      </p>
      {blocked && session ? (
        <div className={styles.breakPrompt} role="alertdialog" aria-labelledby="break-title" aria-describedby="break-body">
          <h2 id="break-title">Time for a break</h2>
          <p id="break-body">
            {session.reasons.map((r) => REASON_TEXT[r] ?? r).join(" and ")}. Decisions are paused.{" "}
            {session.active
              ? `Take at least ${session.break_minutes} minutes away from the queue; about ${Math.ceil(breakLeft)} minutes remain.`
              : "Please stop reviewing for today and pick it up tomorrow."}{" "}
            If anything you saw is staying with you, raise it at the weekly debrief or with the incident contact.
          </p>
          <button type="button" onClick={() => void refresh()}>
            Check again
          </button>
        </div>
      ) : null}
    </div>
  );
}
