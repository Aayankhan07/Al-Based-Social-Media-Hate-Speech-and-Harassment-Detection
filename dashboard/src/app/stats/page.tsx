"use client";

import { useCallback, useEffect, useState } from "react";
import { errorMessage, getStats } from "@/lib/api";
import { pct } from "@/lib/reviewer";
import type { Stats } from "@/lib/types";
import styles from "./page.module.css";

const KNOWN: { key: keyof Stats & string; label: string; kind: "count" | "rate" }[] = [
  { key: "total_results", label: "Posts moderated", kind: "count" },
  { key: "needs_review", label: "Awaiting review", kind: "count" },
  { key: "reviewed", label: "Reviewed", kind: "count" },
  { key: "passed", label: "Passed", kind: "count" },
  { key: "escalated", label: "Escalated", kind: "count" },
  { key: "auto_labelled", label: "Auto-labelled", kind: "count" },
  { key: "labels_emitted", label: "Labels emitted", kind: "count" },
  { key: "escalation_rate", label: "Escalation rate", kind: "rate" },
  { key: "overturn_rate", label: "Reviewer overturn rate", kind: "rate" },
  { key: "open_appeals", label: "Open appeals", kind: "count" },
];

function pretty(key: string): string {
  return key.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

export default function StatsPage() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setStats(await getStats());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const knownKeys = new Set(KNOWN.map((k) => k.key));
  const extra = stats ? Object.entries(stats).filter(([k, v]) => !knownKeys.has(k) && v !== undefined && v !== null) : [];

  return (
    <div>
      <div className={styles.toolbar}>
        <h1>Stats</h1>
        <button type="button" onClick={() => void load()} disabled={loading}>
          Refresh
        </button>
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {loading && !stats ? <p className="muted">Loading…</p> : null}
      {stats && (
        <dl className={styles.grid}>
          {KNOWN.filter((k) => stats[k.key] !== undefined && stats[k.key] !== null).map((k) => {
            const v = stats[k.key];
            const num = typeof v === "number" ? v : Number(v);
            return (
              <div key={k.key} className={`card ${styles.cardItem}`}>
                <dt>{k.label}</dt>
                <dd>{k.kind === "rate" ? pct(num, 1) : Number.isFinite(num) ? num.toLocaleString() : String(v)}</dd>
              </div>
            );
          })}
          {extra.map(([k, v]) => {
            const isRate = /rate|ratio|share/.test(k) && typeof v === "number" && v <= 1;
            return (
              <div key={k} className={`card ${styles.cardItem}`}>
                <dt>{pretty(k)}</dt>
                <dd>{isRate ? pct(v as number, 1) : typeof v === "number" ? v.toLocaleString() : String(v)}</dd>
              </div>
            );
          })}
        </dl>
      )}
    </div>
  );
}
