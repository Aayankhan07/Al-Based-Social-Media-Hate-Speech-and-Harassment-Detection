"use client";

import { useCallback, useEffect, useState } from "react";
import { errorMessage, getAppeals, resolveAppeal } from "@/lib/api";
import { formatDate, useReviewerId } from "@/lib/reviewer";
import type { Appeal, AppealStatus } from "@/lib/types";
import styles from "./page.module.css";

export default function AppealsPage() {
  const [status, setStatus] = useState<AppealStatus>("open");
  const [appeals, setAppeals] = useState<Appeal[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [reviewerId] = useReviewerId();

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const page = await getAppeals(status);
      setAppeals(page.items);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [status]);

  useEffect(() => {
    void load();
  }, [load]);

  async function resolve(appeal: Appeal, outcome: "upheld" | "overturned") {
    if (!reviewerId.trim()) {
      setError("Set a reviewer id in the header before resolving appeals.");
      return;
    }
    setBusy(appeal.post_id);
    setError(null);
    try {
      await resolveAppeal(appeal.post_id, outcome, reviewerId.trim());
      setAppeals((prev) => prev.filter((a) => a.post_id !== appeal.post_id));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  return (
    <div>
      <div className={styles.toolbar}>
        <h1>Appeals</h1>
        <label>
          Status{" "}
          <select value={status} onChange={(e) => setStatus(e.target.value as AppealStatus)}>
            <option value="open">open</option>
            <option value="upheld">upheld</option>
            <option value="overturned">overturned</option>
          </select>
        </label>
        <button type="button" onClick={() => void load()} disabled={loading}>
          Refresh
        </button>
      </div>
      <p className="muted">
        <strong>Uphold</strong> keeps the original decision. <strong>Overturn</strong> reverses it (labels are negated, never deleted).
      </p>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {loading ? (
        <p className="muted">Loading…</p>
      ) : appeals.length === 0 ? (
        <p className="muted">No {status} appeals.</p>
      ) : (
        <ul className={styles.list}>
          {appeals.map((a) => (
            <li key={`${a.post_id}-${a.created_at}`} className="card">
              <div className={styles.head}>
                <code>{a.post_id}</code>
                <span className="badge">{a.status}</span>
                <span className="muted">
                  by <code>{a.appellant_id}</code> · {formatDate(a.created_at)}
                </span>
                {a.resolved_at ? (
                  <span className="muted">
                    resolved {formatDate(a.resolved_at)} by <code>{a.resolver_id ?? "?"}</code>
                  </span>
                ) : null}
              </div>
              <p className={styles.text}>{a.text}</p>
              {a.status === "open" && (
                <div className={styles.actions} role="group" aria-label={`Resolve appeal for ${a.post_id}`}>
                  <button type="button" onClick={() => void resolve(a, "upheld")} disabled={busy === a.post_id}>
                    Uphold decision
                  </button>
                  <button type="button" className="primary" onClick={() => void resolve(a, "overturned")} disabled={busy === a.post_id}>
                    Overturn decision
                  </button>
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
