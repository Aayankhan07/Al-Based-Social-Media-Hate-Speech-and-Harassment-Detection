"use client";

import { useEffect, useState } from "react";
import { errorMessage, getAllowlist, getPolicy, getStrength, putAllowlist, putStrength } from "@/lib/api";
import type { PolicyInfo, StrengthLevel } from "@/lib/types";
import styles from "./page.module.css";

export default function SettingsPage() {
  const [level, setLevel] = useState<StrengthLevel | null>(null);
  const [words, setWords] = useState("");
  const [savedWords, setSavedWords] = useState("");
  const [policy, setPolicy] = useState<PolicyInfo | null>(null);
  const [showPolicy, setShowPolicy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [s, a] = await Promise.all([getStrength(), getAllowlist()]);
        if (cancelled) return;
        setLevel(s.strength);
        const joined = (a.allowlist ?? []).join("\n");
        setWords(joined);
        setSavedWords(joined);
      } catch (err) {
        if (!cancelled) setError(errorMessage(err));
      }
      try {
        const p = await getPolicy();
        if (!cancelled) setPolicy(p);
      } catch {
        /* policy text is optional on this page */
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  async function changeStrength(next: StrengthLevel) {
    setBusy(true);
    setError(null);
    setNotice(null);
    const previous = level;
    setLevel(next);
    try {
      const res = await putStrength(next);
      setLevel(res.strength ?? next);
      setNotice(`Strength set to ${res.strength ?? next} (low ${res.thresholds.low}, high ${res.thresholds.high}).`);
    } catch (err) {
      setLevel(previous);
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  async function saveAllowlist() {
    setBusy(true);
    setError(null);
    setNotice(null);
    const list = Array.from(
      new Set(
        words
          .split(/[\n,]/)
          .map((w) => w.trim())
          .filter(Boolean),
      ),
    );
    try {
      const res = await putAllowlist(list);
      const joined = (res.allowlist ?? list).join("\n");
      setWords(joined);
      setSavedWords(joined);
      setNotice(`Allow-list saved (${(res.allowlist ?? list).length} words).`);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className={styles.page}>
      <h1>Settings</h1>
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

      <section className="card">
        <h2>Strength</h2>
        <p className="muted">
          <strong>Low</strong> uses the calibrated thresholds as configured. <strong>High</strong> caps the escalation threshold at 0.2 and the
          auto-label threshold at 0.85 for every target group, so more posts reach the queue and labels.
        </p>
        <fieldset className={styles.fieldset} disabled={busy || level === null}>
          <legend>Moderation strength</legend>
          {(["low", "high"] as StrengthLevel[]).map((opt) => (
            <label key={opt} className={styles.radio}>
              <input type="radio" name="strength" value={opt} checked={level === opt} onChange={() => void changeStrength(opt)} />
              {opt === "low" ? "Low" : "High"}
            </label>
          ))}
          {level === null && <span className="muted">loading…</span>}
        </fieldset>
      </section>

      <section className="card">
        <h2>Allow-list</h2>
        <p className="muted">
          Whole-word keywords (one per line or comma separated) that soften the decision by one step: an escalated post passes, and an
          auto-labelled post goes to the reasoner and review queue instead. Use for reclaimed terms, community names and known false positives.
        </p>
        <label className={styles.textareaLabel}>
          <span className="visually-hidden">Allow-list words</span>
          <textarea value={words} onChange={(e) => setWords(e.target.value)} rows={10} spellCheck={false} />
        </label>
        <div className={styles.row}>
          <button type="button" className="primary" onClick={() => void saveAllowlist()} disabled={busy || words === savedWords}>
            Save allow-list
          </button>
          <button type="button" onClick={() => setWords(savedWords)} disabled={busy || words === savedWords}>
            Discard changes
          </button>
        </div>
      </section>

      <section className="card">
        <h2>Policy</h2>
        {policy ? (
          <>
            <p className="muted">
              Version <code>{policy.version}</code>. Clause ids cited in decisions come from this document.
            </p>
            <button type="button" onClick={() => setShowPolicy((s) => !s)} aria-expanded={showPolicy}>
              {showPolicy ? "Hide policy text" : "Show policy text"}
            </button>
            {showPolicy && <pre className={styles.policy}>{policy.text}</pre>}
          </>
        ) : (
          <p className="muted">Policy text unavailable.</p>
        )}
      </section>
    </div>
  );
}
