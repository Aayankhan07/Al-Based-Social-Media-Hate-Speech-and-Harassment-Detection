"""Thread and (author, target) features for the harassment model (docs/10-roadmap.md, Phase 4).

A thread is a list of ``ThreadEvent`` objects (one per post) carrying the structure
(author, parent post, timestamp) and the fast-tier scores of that post. The target of a
reply is the author of its parent post, as in the annotation guidelines (section 4).

``thread_features`` turns one thread into a fixed-length feature dict whose keys are
``FEATURE_NAMES``. The same function serves three callers:

* the CGA-CMV evaluation (a conversation prefix, every post scored);
* the own Bluesky corpus (a sampled reply thread, every post scored);
* the runtime aggregator (flagged events aimed at one target, where per-post scores are
  unknown and passed as ``NaN``; the gradient-boosted model handles missing values natively).

Everything is pure Python and deterministic; timestamps are seconds since the epoch.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

DAY_S = 86_400.0


@dataclass(frozen=True)
class ThreadEvent:
    post_id: str
    author_id: str
    ts: float
    parent_id: str | None = None
    risk: float = math.nan
    toxic: float = math.nan
    harass: float = math.nan
    hate: float = math.nan
    text_len: float = math.nan
    target_id: str | None = None  # explicit target; otherwise the parent's author


FEATURE_NAMES: tuple[str, ...] = (
    # size and shape
    "n_posts",
    "n_authors",
    "top_author_share",
    "max_depth",
    "mean_depth",
    # timing (log1p seconds)
    "duration_log",
    "mean_gap_log",
    "min_gap_log",
    "last_gap_log",
    # fast-tier risk aggregates over the thread
    "risk_max",
    "risk_mean",
    "risk_std",
    "risk_last",
    "risk_last2_mean",
    "risk_slope",
    "toxic_max",
    "toxic_mean",
    "harass_max",
    "harass_mean",
    "hate_max",
    # flagged-post counts (risk >= flag threshold)
    "n_flagged",
    "frac_flagged",
    "n_flagged_authors",
    "max_flagged_per_author",
    # (author, target) interaction
    "n_pairs",
    "max_authors_per_target",
    "max_pair_replies",
    "reciprocal_pairs",
    "max_exchange_run",
    # rule-shaped counts (the same quantities the pile_on / repeat_targeting rules use)
    "pile_on_authors",
    "repeat_days",
    # text length
    "len_mean_log",
    "len_last_log",
)


def to_epoch(ts: float | int | datetime) -> float:
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        return ts.timestamp()
    return float(ts)


def _finite(values: Iterable[float]) -> list[float]:
    return [v for v in values if v is not None and not math.isnan(v)]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0 if values else math.nan
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def _slope(values: Sequence[float]) -> float:
    """Least-squares slope of ``values`` against position; 0 for a single point."""
    n = len(values)
    if n == 0:
        return math.nan
    if n == 1:
        return 0.0
    xm = (n - 1) / 2
    ym = _mean(values)
    num = sum((i - xm) * (v - ym) for i, v in enumerate(values))
    den = sum((i - xm) ** 2 for i in range(n))
    return num / den if den else 0.0


def _log1p(x: float) -> float:
    return math.log1p(max(x, 0.0)) if not math.isnan(x) else math.nan


def _depths(events: Sequence[ThreadEvent]) -> list[int]:
    by_id = {e.post_id: e for e in events}
    cache: dict[str, int] = {}

    def depth(pid: str, guard: int = 0) -> int:
        if pid in cache:
            return cache[pid]
        ev = by_id[pid]
        if ev.parent_id is None or ev.parent_id not in by_id or guard > len(by_id):
            d = 0 if ev.parent_id is None else 1  # parent outside the view counts as depth 1
        else:
            d = depth(ev.parent_id, guard + 1) + 1
        cache[pid] = d
        return d

    return [depth(e.post_id) for e in events]


def targets(events: Sequence[ThreadEvent]) -> list[str | None]:
    """Target of each event: explicit ``target_id``, else the author of its parent post."""
    author_of = {e.post_id: e.author_id for e in events}
    out: list[str | None] = []
    for e in events:
        if e.target_id is not None:
            out.append(e.target_id)
        elif e.parent_id is not None:
            out.append(author_of.get(e.parent_id))
        else:
            out.append(None)
    return out


def max_window_distinct(times_authors: Sequence[tuple[float, str]], window_s: float) -> int:
    """Largest number of distinct authors inside any window ``[t - window_s, t]``."""
    ordered = sorted(times_authors)
    best = 0
    lo = 0
    counts: dict[str, int] = defaultdict(int)
    for t, author in ordered:
        counts[author] += 1
        while ordered[lo][0] < t - window_s:
            a = ordered[lo][1]
            counts[a] -= 1
            if counts[a] == 0:
                del counts[a]
            lo += 1
        best = max(best, len(counts))
    return best


def thread_features(
    events: Sequence[ThreadEvent],
    *,
    flag_threshold: float = 0.5,
    pile_on_window_s: float = 24 * 3600.0,
    repeat_window_s: float = 30 * DAY_S,
) -> dict[str, float]:
    """Feature dict (keys ``FEATURE_NAMES``) for one thread; events are sorted by time here."""
    evs = sorted(events, key=lambda e: (to_epoch(e.ts), e.post_id))
    n = len(evs)
    feats: dict[str, float] = dict.fromkeys(FEATURE_NAMES, math.nan)
    if n == 0:
        feats.update(n_posts=0.0, n_authors=0.0)
        return feats

    authors = [e.author_id for e in evs]
    per_author: dict[str, int] = defaultdict(int)
    for a in authors:
        per_author[a] += 1
    feats["n_posts"] = float(n)
    feats["n_authors"] = float(len(per_author))
    feats["top_author_share"] = max(per_author.values()) / n

    depths = _depths(evs)
    feats["max_depth"] = float(max(depths))
    feats["mean_depth"] = float(_mean(depths))

    times = [to_epoch(e.ts) for e in evs]
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    feats["duration_log"] = _log1p(times[-1] - times[0])
    feats["mean_gap_log"] = _log1p(_mean(gaps)) if gaps else 0.0
    feats["min_gap_log"] = _log1p(min(gaps)) if gaps else 0.0
    feats["last_gap_log"] = _log1p(gaps[-1]) if gaps else 0.0

    risk = [e.risk for e in evs]
    rf = _finite(risk)
    if rf:
        feats["risk_max"] = max(rf)
        feats["risk_mean"] = _mean(rf)
        feats["risk_std"] = _std(rf)
        feats["risk_last"] = rf[-1]
        feats["risk_last2_mean"] = _mean(rf[-2:])
        feats["risk_slope"] = _slope(rf)
    for name, attr in (("toxic", "toxic"), ("harass", "harass")):
        vals = _finite(getattr(e, attr) for e in evs)
        if vals:
            feats[f"{name}_max"] = max(vals)
            feats[f"{name}_mean"] = _mean(vals)
    hate = _finite(e.hate for e in evs)
    if hate:
        feats["hate_max"] = max(hate)

    # Flagged posts. Without scores (runtime view of flagged events) every post counts as flagged.
    flagged = [e for e in evs if math.isnan(e.risk) or e.risk >= flag_threshold]
    feats["n_flagged"] = float(len(flagged))
    feats["frac_flagged"] = len(flagged) / n
    flag_authors: dict[str, int] = defaultdict(int)
    for e in flagged:
        flag_authors[e.author_id] += 1
    feats["n_flagged_authors"] = float(len(flag_authors))
    feats["max_flagged_per_author"] = float(max(flag_authors.values(), default=0))

    tgts = targets(evs)
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    authors_per_target: dict[str, set[str]] = defaultdict(set)
    for e, t in zip(evs, tgts, strict=True):
        if t is None or t == e.author_id:
            continue
        pair_counts[(e.author_id, t)] += 1
        authors_per_target[t].add(e.author_id)
    feats["n_pairs"] = float(len(pair_counts))
    feats["max_authors_per_target"] = float(max((len(v) for v in authors_per_target.values()), default=0))
    feats["max_pair_replies"] = float(max(pair_counts.values(), default=0))
    feats["reciprocal_pairs"] = float(sum(1 for (a, b) in pair_counts if a < b and (b, a) in pair_counts))
    # Longest run of consecutive posts alternating between the same two authors (a, b, a, b -> 4).
    run, best = 1, 1
    for i in range(1, n):
        if authors[i] == authors[i - 1]:
            run = 1
        elif run == 1 or authors[i] == authors[i - 2]:
            run += 1
        else:
            run = 2
        best = max(best, run)
    feats["max_exchange_run"] = float(best)

    # Rule-shaped counts over flagged replies, per target.
    flagged_ids = {e.post_id for e in flagged}
    per_target_flagged: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for e, t, ts in zip(evs, tgts, times, strict=True):
        if e.post_id in flagged_ids and t is not None and t != e.author_id:
            per_target_flagged[t].append((ts, e.author_id))
    feats["pile_on_authors"] = float(
        max((max_window_distinct(v, pile_on_window_s) for v in per_target_flagged.values()), default=0)
    )
    best_days = 0
    for v in per_target_flagged.values():
        by_author: dict[str, list[float]] = defaultdict(list)
        for ts, a in v:
            by_author[a].append(ts)
        for ts_list in by_author.values():
            ts_list.sort()
            lo = 0
            for hi in range(len(ts_list)):
                while ts_list[lo] < ts_list[hi] - repeat_window_s:
                    lo += 1
                days = {datetime.fromtimestamp(t, UTC).date() for t in ts_list[lo : hi + 1]}
                best_days = max(best_days, len(days))
    feats["repeat_days"] = float(best_days)

    lens = _finite(e.text_len for e in evs)
    if lens:
        feats["len_mean_log"] = _log1p(_mean(lens))
        feats["len_last_log"] = _log1p(lens[-1])
    return feats


def feature_vector(feats: dict[str, float], names: Sequence[str] = FEATURE_NAMES) -> list[float]:
    return [float(feats.get(k, math.nan)) for k in names]


__all__ = [
    "DAY_S",
    "FEATURE_NAMES",
    "ThreadEvent",
    "feature_vector",
    "max_window_distinct",
    "targets",
    "thread_features",
    "to_epoch",
]
