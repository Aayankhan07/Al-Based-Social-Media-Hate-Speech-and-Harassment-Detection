import type { ReactNode } from "react";
import type { RationaleSpan } from "@/lib/types";

interface Props {
  text: string;
  spans: RationaleSpan[];
}

/**
 * Render `text` with each rationale span wrapped in <mark>. Spans are clipped to
 * the text, sorted and merged so overlapping spans never produce broken markup.
 */
export default function HighlightedText({ text, spans }: Props) {
  const clean = spans
    .map((s) => ({ start: Math.max(0, Math.min(s.start, text.length)), end: Math.max(0, Math.min(s.end, text.length)), score: s.score }))
    .filter((s) => s.end > s.start)
    .sort((a, b) => a.start - b.start);

  const merged: { start: number; end: number; score: number }[] = [];
  for (const s of clean) {
    const last = merged[merged.length - 1];
    if (last && s.start <= last.end) {
      last.end = Math.max(last.end, s.end);
      last.score = Math.max(last.score, s.score);
    } else {
      merged.push({ ...s });
    }
  }

  if (merged.length === 0) return <>{text}</>;

  const parts: ReactNode[] = [];
  let cursor = 0;
  merged.forEach((s, i) => {
    if (s.start > cursor) parts.push(<span key={`t${i}`}>{text.slice(cursor, s.start)}</span>);
    parts.push(
      <mark key={`m${i}`} title={`rationale score ${s.score.toFixed(2)}`}>
        {text.slice(s.start, s.end)}
      </mark>,
    );
    cursor = s.end;
  });
  if (cursor < text.length) parts.push(<span key="tail">{text.slice(cursor)}</span>);
  return <>{parts}</>;
}
