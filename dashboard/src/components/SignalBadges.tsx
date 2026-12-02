import type { AggregatorSignal } from "@/lib/types";

const LABELS: Record<AggregatorSignal["signal"], string> = {
  pile_on: "pile-on",
  repeat_targeting: "repeat targeting",
};

export default function SignalBadges({ signals }: { signals: AggregatorSignal[] }) {
  if (!signals || signals.length === 0) return null;
  return (
    <span aria-label="Aggregator signals">
      {signals.map((s, i) => (
        <span
          key={`${s.signal}-${s.target_id}-${i}`}
          className={`badge level-${s.level}`}
          title={`${LABELS[s.signal]} on ${s.target_id}: ${s.count} posts by ${s.author_ids.length} authors (${s.window_start} to ${s.window_end})`}
        >
          {LABELS[s.signal] ?? s.signal} · {s.level} · {s.count}
        </span>
      ))}
    </span>
  );
}
