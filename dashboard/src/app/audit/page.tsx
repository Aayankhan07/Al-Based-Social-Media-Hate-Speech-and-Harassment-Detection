"use client";

import { useCallback, useEffect, useState } from "react";
import DecisionBadge from "@/components/DecisionBadge";
import { auditExportUrl, errorMessage, getAudit, validateAudit } from "@/lib/api";
import { formatDate } from "@/lib/reviewer";
import type { AuditRecord, AuditValidation } from "@/lib/types";
import styles from "./page.module.css";

const PAGE_SIZE = 50;

export default function AuditPage() {
  const [records, setRecords] = useState<AuditRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [validation, setValidation] = useState<AuditValidation | null>(null);
  const [validating, setValidating] = useState(false);

  const runValidation = useCallback(async () => {
    setValidating(true);
    setError(null);
    try {
      setValidation(await validateAudit());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setValidating(false);
    }
  }, []);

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
        <a href={auditExportUrl("jsonl")} download="audit.jsonl">
          Export JSONL
        </a>
        <a href={auditExportUrl("csv")} download="audit.csv">
          Export CSV
        </a>
        <button type="button" onClick={() => void runValidation()} disabled={validating}>
          {validating ? "Validating…" : "Validate Article 17 fields"}
        </button>
      </div>
      {validation ? (
        <p className={validation.ok && validation.chain.ok ? "notice" : "error"} role="status">
          {validation.valid} of {validation.records} records carry every Article 17 field; hash chain{" "}
          {validation.chain.ok ? "intact" : `broken at ${validation.chain.first_bad ?? "?"}`}.
          {validation.invalid.length ? ` First problem: ${validation.invalid[0].problems.join("; ")}` : ""}
        </p>
      ) : null}
      <p className="muted">
        One append-only, hash-chained record per decision, shaped after the DSA Article 17 statement of reasons: the restriction and its
        scope, the facts relied on, whether automated means were used, the ground (policy clause and version) with an explanation, and the
        redress routes. Hover a restriction to read the facts summary.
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
              <th scope="col">Decided by</th>
              <th scope="col">Restriction</th>
              <th scope="col">Reviewer</th>
              <th scope="col">Model version</th>
              <th scope="col">Policy version</th>
            </tr>
          </thead>
          <tbody>
            {records.length === 0 && !loading ? (
              <tr>
                <td colSpan={11} className="muted">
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
                  <td>{r.decided_by ?? <span className="muted">n/a</span>}</td>
                  <td title={r.facts?.summary ?? undefined}>{r.restriction ?? <span className="muted">n/a</span>}</td>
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
