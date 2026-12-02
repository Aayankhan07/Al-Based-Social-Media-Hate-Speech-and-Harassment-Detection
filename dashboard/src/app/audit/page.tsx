"use client";

import { useCallback, useEffect, useState } from "react";
import DecisionBadge from "@/components/DecisionBadge";
import { errorMessage, getAudit } from "@/lib/api";
import { formatDate } from "@/lib/reviewer";
import type { AuditRecord } from "@/lib/types";
import styles from "./page.module.css";

const PAGE_SIZE = 50;

export default function AuditPage() {
  const [records, setRecords] = useState<AuditRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const page = await getAudit(PAGE_SIZE, offset);
      setRecords(page.items);
      setTotal(page.total);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [offset]);

  useEffect(() => {
    void load();
  }, [load]);

  const pageNo = Math.floor(offset / PAGE_SIZE) + 1;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div>
      <div className={styles.toolbar}>
        <h1>Audit log</h1>
        <span className="muted">
          {total} records · page {pageNo} of {pages}
        </span>
        <button type="button" onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))} disabled={offset === 0 || loading}>
          Previous
        </button>
        <button type="button" onClick={() => setOffset((o) => o + PAGE_SIZE)} disabled={offset + PAGE_SIZE >= total || loading}>
          Next
        </button>
        <button type="button" onClick={() => void load()} disabled={loading}>
          Refresh
        </button>
      </div>
      <p className="muted">
        One append-only record per decision, shaped after DSA Article 17: decision, ground (policy clause and version), whether it was automated,
        model and policy versions, and the redress route.
      </p>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div className={styles.tableWrap}>
        <table className="data">
          <thead>
            <tr>
              <th scope="col">Created</th>
              <th scope="col">Post</th>
              <th scope="col">Platform</th>
              <th scope="col">Decision</th>
              <th scope="col">Clause</th>
              <th scope="col">Automated</th>
              <th scope="col">Reviewer</th>
              <th scope="col">Model version</th>
              <th scope="col">Policy version</th>
            </tr>
          </thead>
          <tbody>
            {records.length === 0 && !loading ? (
              <tr>
                <td colSpan={9} className="muted">
                  No audit records.
                </td>
              </tr>
            ) : (
              records.map((r) => (
                <tr key={r.audit_id}>
                  <td className={styles.nowrap}>{formatDate(r.created_at)}</td>
                  <td>
                    <code title={`content_ref ${r.content_ref}`}>{r.post_id}</code>
                  </td>
                  <td>{r.platform}</td>
                  <td>
                    <DecisionBadge decision={r.decision} /> <span className="muted">sev {r.decision.severity}</span>
                  </td>
                  <td>
                    {r.ground?.policy_clause ?? r.decision.policy_clause}
                    {r.ground?.basis ? <span className="muted"> ({r.ground.basis})</span> : null}
                  </td>
                  <td>{r.automated ? "yes" : "no"}</td>
                  <td>{r.reviewer_id ? <code>{r.reviewer_id}</code> : <span className="muted">system</span>}</td>
                  <td>
                    <code>{r.model_version}</code>
                  </td>
                  <td>
                    <code>{r.policy_version}</code>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
