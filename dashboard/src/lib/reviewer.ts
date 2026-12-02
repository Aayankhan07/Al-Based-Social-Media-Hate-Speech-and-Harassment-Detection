"use client";

import { useCallback, useEffect, useState } from "react";

const KEY = "hhd.reviewer_id";

/** Reviewer pseudonym persisted in localStorage so every page shares it. */
export function useReviewerId(): [string, (id: string) => void] {
  const [id, setId] = useState("");
  useEffect(() => {
    try {
      const stored = window.localStorage.getItem(KEY);
      if (stored) setId(stored);
    } catch {
      /* storage unavailable (private mode); fall back to in-memory */
    }
  }, []);
  const update = useCallback((next: string) => {
    setId(next);
    try {
      window.localStorage.setItem(KEY, next);
    } catch {
      /* ignore */
    }
  }, []);
  return [id, update];
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function pct(v: number | undefined | null, digits = 0): string {
  if (v === undefined || v === null || Number.isNaN(v)) return "n/a";
  return `${(v * 100).toFixed(digits)}%`;
}
