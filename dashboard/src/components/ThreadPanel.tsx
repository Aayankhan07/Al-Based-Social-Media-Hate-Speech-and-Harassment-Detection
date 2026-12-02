"use client";

import { useEffect, useState } from "react";
import { errorMessage, getThread } from "@/lib/api";
import { formatDate } from "@/lib/reviewer";
import type { ThreadView } from "@/lib/types";
import DecisionBadge from "./DecisionBadge";
import SoftText from "./SoftText";
import styles from "./Wellbeing.module.css";

interface Props {
  postId: string;
  soften: boolean;
}

/** The stored thread around a queue item (FR-24), shown when the item carries a harassment signal. */
export default function ThreadPanel({ postId, soften }: Props) {
  const [thread, setThread] = useState<ThreadView | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setThread(null);
    setError(null);
    getThread(postId)
      .then((t) => {
        if (!cancelled) setThread(t);
      })
      .catch((err) => {
        if (!cancelled) setError(errorMessage(err));
      });
    return () => {
      cancelled = true;
    };
  }, [postId]);

  return (
    <section className={styles.thread} aria-label="Thread">
      <h3>Thread{thread ? ` (${thread.items.length} stored posts)` : ""}</h3>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {!thread && !error ? <p className="muted">Loading thread…</p> : null}
      {thread ? (
        <ol className={styles.threadList}>
          {thread.items.map((entry) => (
            <li
              key={entry.post.post_id}
              className={entry.is_selected ? styles.threadSelected : undefined}
              aria-current={entry.is_selected ? "true" : undefined}
            >
              <div className={styles.threadMeta}>
                <code>{entry.post.author_id}</code>
                <span className="muted">{formatDate(entry.post.created_at)}</span>
                {entry.post.post_id === thread.root ? <span className="badge">root</span> : null}
                {entry.is_selected ? <span className="badge">this item</span> : null}
                {entry.system_decision ? <DecisionBadge decision={entry.system_decision} /> : null}
              </div>
              <SoftText soften={soften} revealKey={entry.post.post_id}>
                <span>{entry.post.text}</span>
              </SoftText>
            </li>
          ))}
        </ol>
      ) : null}
    </section>
  );
}
