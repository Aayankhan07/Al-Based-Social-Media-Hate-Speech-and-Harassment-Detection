"""Annotation tooling for the own thread corpus (docs/09-annotation-guidelines.md, docs/05 section 5.3).

Three pieces, all pure functions so they are tested on synthetic data:

* **Sampling.** ``load_store_posts`` reads moderation results from the de-identified store
  (the SQLite/Postgres ``results`` table) into one row per post; ``stratified_sample`` draws
  1,000 to 2,000 threads in the three strata of the data plan (A random per day 40%, B
  score-boosted 40%, C structure-boosted 20%) and records stratum and weight on every thread.
* **Label Studio tasks.** ``reply_tasks`` and ``thread_tasks`` build import JSON for the two
  configs in ``config/label_studio/``; fast-tier rationale spans travel as predictions so the
  highlight is shown first, and items are interleaved by risk (guidelines section 10).
* **Export.** ``parse_export`` reads a Label Studio JSON export; ``build_corpus`` aggregates
  the per-annotator records into the own-corpus parquet (``eval.own_corpus``) with soft labels,
  hard majority labels and the raw annotations kept; ``agreement_table`` reports Krippendorff's
  alpha per head against the section 8 targets.

Annotator identities are pseudonymised (``ann-`` plus a hash of the Label Studio user) before
anything is written.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from eval.agreement import alpha_from_units
from hhd.aggregate.features import ThreadEvent, thread_features
from hhd.config import REPO_ROOT
from hhd.schemas import HARASS_TYPES, HATE3_LABELS

LABEL_STUDIO_DIR = REPO_ROOT / "config" / "label_studio"
REPLY_CONFIG = LABEL_STUDIO_DIR / "reply_v1.xml"
THREAD_CONFIG = LABEL_STUDIO_DIR / "thread_v1.xml"

# Section 8 targets.
ALPHA_TARGETS: dict[str, float] = {
    "hate3": 0.50,
    "toxic": 0.60,
    "severity": 0.55,
    **{f"harass_{t}": 0.50 for t in HARASS_TYPES},
}
ALL_DISAGREE_TARGET = 0.05
STRATUM_SHARES: dict[str, float] = {"A": 0.40, "B": 0.40, "C": 0.20}
MIN_REPLIES = 3
MAX_POSTS = 50


def pseudonymise_annotator(user: Any) -> str:
    if isinstance(user, Mapping):
        user = user.get("id", user.get("email", json.dumps(user, sort_keys=True)))
    return "ann-" + hashlib.sha256(str(user).encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Sampling from the de-identified store
# ---------------------------------------------------------------------------


def posts_from_results(payloads: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """``ModerationResult`` JSON payloads -> one row per post with structure and fast-tier fields."""
    rows: list[dict[str, Any]] = []
    for r in payloads:
        post, router, score = r.get("post", {}), r.get("router", {}), r.get("score", {})
        root = post.get("reply_root") or post.get("post_id")
        rows.append(
            {
                "thread_id": str(root),
                "post_id": str(post.get("post_id")),
                "parent_id": post.get("reply_parent"),
                "author_id": str(post.get("author_id")),
                "target_id": post.get("parent_author_id"),
                "created_at": pd.Timestamp(post.get("created_at")).tz_convert(UTC)
                if pd.Timestamp(post.get("created_at")).tzinfo
                else pd.Timestamp(post.get("created_at")).tz_localize(UTC),
                "text": post.get("text_norm") or post.get("text") or "",
                "band": router.get("band", "pass"),
                "risk": float(router.get("score", 0.0) or 0.0),
                "rationale": json.dumps(score.get("rationale", [])),
                "signals": json.dumps([s.get("signal") for s in r.get("signals", [])]),
            }
        )
    cols = ["thread_id", "post_id", "parent_id", "author_id", "target_id", "created_at", "text", "band", "risk", "rationale", "signals"]
    return pd.DataFrame(rows, columns=cols)


def load_store_posts(database_url: str) -> pd.DataFrame:
    """Read every stored moderation result (read-only) and return ``posts_from_results`` rows."""
    from sqlalchemy import create_engine, text

    engine = create_engine(database_url)
    with engine.connect() as conn:
        payloads = [r[0] for r in conn.execute(text("SELECT payload FROM results"))]
    engine.dispose()
    return posts_from_results(json.loads(p) if isinstance(p, str) else p for p in payloads)


def thread_summary(posts: pd.DataFrame, pile_on_authors: int = 5, repeat_days: int = 3) -> pd.DataFrame:
    """One row per thread: reply counts, eligibility for strata A, B and C, completeness."""
    rows: list[dict[str, Any]] = []
    for tid, g in posts.groupby("thread_id", sort=True):
        replies = g[g["post_id"] != tid]
        evs = [
            ThreadEvent(post_id=str(r["post_id"]), author_id=str(r["author_id"]), ts=pd.Timestamp(r["created_at"]).timestamp(),
                        parent_id=None if pd.isna(r["parent_id"]) else str(r["parent_id"]),
                        target_id=None if pd.isna(r["target_id"]) else str(r["target_id"]))
            for r in g.to_dict("records")
        ]
        # Risk is left missing, so every reply counts: structure only, as stratum C requires.
        feats = thread_features(evs)
        rows.append(
            {
                "thread_id": tid,
                "n_posts": len(g),
                "n_replies": len(replies),
                "n_repliers": replies["author_id"].nunique(),
                "complete": bool((g["post_id"] == tid).any()),
                "day": pd.Timestamp(g["created_at"].min()).date().isoformat(),
                "max_risk": float(g["risk"].max()),
                "boosted_score": bool(replies["band"].isin(["escalate", "auto_label"]).any()),
                "boosted_structure": bool(
                    feats["pile_on_authors"] >= pile_on_authors or feats["repeat_days"] >= repeat_days
                ),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["eligible"] = df["n_replies"] >= MIN_REPLIES
    df["eligible_A"] = df["eligible"] & (df["n_replies"] >= 5) & (df["n_repliers"] >= 3)
    df["eligible_B"] = df["eligible"] & df["boosted_score"]
    df["eligible_C"] = df["eligible"] & df["boosted_structure"]
    return df


def _uniform_per_day(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> list[str]:
    """Up to ``n`` threads, allocated to days in proportion to each day's eligible threads."""
    if n <= 0 or pool.empty:
        return []
    if len(pool) <= n:
        return pool["thread_id"].tolist()
    picked: list[str] = []
    days = pool.groupby("day")
    quotas = {d: len(g) * n / len(pool) for d, g in days}
    base = {d: int(math.floor(q)) for d, q in quotas.items()}
    short = n - sum(base.values())
    for d in sorted(quotas, key=lambda d: quotas[d] - base[d], reverse=True)[:short]:
        base[d] += 1
    for d, g in days:
        k = min(base[d], len(g))
        picked += rng.choice(g["thread_id"].to_numpy(), size=k, replace=False).tolist()
    return picked


def stratified_sample(
    summary: pd.DataFrame, n_threads: int = 1500, seed: int = 0, shares: Mapping[str, float] = STRATUM_SHARES
) -> pd.DataFrame:
    """``thread_id, stratum, sample_weight, n_eligible`` for the sampled threads.

    Stratum A is drawn first, uniformly per day from all A-eligible threads, so it gives the
    base-rate estimate; B and C are drawn from their eligible threads not already taken. A
    stratum short of eligible threads takes all it has (the shortfall is visible in the output).
    ``sample_weight`` is eligible / sampled within the stratum; overlap between strata is
    ignored, so use stratum A alone for the headline prevalence.
    """
    rng = np.random.default_rng(seed)
    taken: set[str] = set()
    out: list[dict[str, Any]] = []
    for stratum in ("A", "B", "C"):
        pool = summary[summary[f"eligible_{stratum}"] & ~summary["thread_id"].isin(taken)]
        want = int(round(n_threads * shares.get(stratum, 0.0)))
        if stratum == "A":
            ids = _uniform_per_day(pool, want, rng)
        else:
            ids = pool["thread_id"].tolist() if len(pool) <= want else rng.choice(pool["thread_id"].to_numpy(), size=want, replace=False).tolist()
        n_elig = int(summary[f"eligible_{stratum}"].sum())
        for tid in ids:
            out.append({"thread_id": tid, "stratum": stratum, "sample_weight": n_elig / max(len(ids), 1), "n_eligible": n_elig})
        taken.update(ids)
    return pd.DataFrame(out, columns=["thread_id", "stratum", "sample_weight", "n_eligible"])


def sampled_posts(posts: pd.DataFrame, sample: pd.DataFrame, max_posts: int = MAX_POSTS) -> pd.DataFrame:
    """Posts of the sampled threads with stratum and weight; threads capped at ``max_posts``
    (latest replies dropped first here; the deepest-branch rule needs the full tree)."""
    df = posts.merge(sample[["thread_id", "stratum", "sample_weight"]], on="thread_id", how="inner")
    df = df.sort_values(["thread_id", "created_at", "post_id"], kind="mergesort")
    df["truncated"] = df.groupby("thread_id")["post_id"].transform("size") > max_posts
    return df.groupby("thread_id", group_keys=False).head(max_posts).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Label Studio tasks
# ---------------------------------------------------------------------------


def _line(row: Mapping[str, Any]) -> str:
    return f"[{row['author_id']}] {row['text']}"


def interleave_by_risk(tasks: list[dict[str, Any]], key: str = "risk") -> list[dict[str, Any]]:
    """High, low, high, low ... so severe items never come in a run (guidelines section 10)."""
    ordered = sorted(tasks, key=lambda t: float(t["data"].get(key, 0.0) or 0.0))
    out: list[dict[str, Any]] = []
    lo, hi = 0, len(ordered) - 1
    while lo <= hi:
        out.append(ordered[hi])
        hi -= 1
        if lo <= hi:
            out.append(ordered[lo])
            lo += 1
    return out


def reply_tasks(posts: pd.DataFrame, context_posts: int = 20, model_version: str = "fast-tier") -> list[dict[str, Any]]:
    """One task per reply (roots are context only), with the fast-tier spans as a prediction."""
    tasks: list[dict[str, Any]] = []
    for tid, g in posts.sort_values(["thread_id", "created_at", "post_id"]).groupby("thread_id", sort=True):
        recs = g.to_dict("records")
        for i, r in enumerate(recs):
            if r["post_id"] == tid:
                continue
            context = "\n".join(_line(c) for c in recs[max(0, i - context_posts) : i]) or "(no earlier posts in view)"
            data = {
                "context": context,
                "text": str(r["text"]),
                "thread_id": str(tid),
                "post_id": str(r["post_id"]),
                "parent_id": None if pd.isna(r.get("parent_id")) else str(r["parent_id"]),
                "author_id": str(r["author_id"]),
                "target_id": None if pd.isna(r.get("target_id")) else str(r["target_id"]),
                "created_at": pd.Timestamp(r["created_at"]).isoformat(),
                "stratum": r.get("stratum"),
                "sample_weight": float(r.get("sample_weight", 1.0)),
                "risk": float(r.get("risk", 0.0) or 0.0),
            }
            task: dict[str, Any] = {"data": data}
            spans = json.loads(r.get("rationale") or "[]") if isinstance(r.get("rationale"), str) else []
            if spans:
                text = data["text"]
                task["predictions"] = [
                    {
                        "model_version": model_version,
                        "result": [
                            {
                                "from_name": "rationale",
                                "to_name": "text",
                                "type": "labels",
                                "value": {"start": int(s["start"]), "end": int(s["end"]), "text": text[int(s["start"]) : int(s["end"])], "labels": ["rationale"]},
                            }
                            for s in spans
                            if 0 <= int(s["start"]) < int(s["end"]) <= len(text)
                        ],
                    }
                ]
            tasks.append(task)
    return interleave_by_risk(tasks)


def thread_tasks(posts: pd.DataFrame, flag_threshold: float = 0.5) -> list[dict[str, Any]]:
    """One task per thread with the computed pile_on / repeat counts from fast-tier flags.
    Re-run with annotator reply labels as ``risk`` to show counts from the annotator's own labels."""
    tasks: list[dict[str, Any]] = []
    for tid, g in posts.sort_values(["thread_id", "created_at", "post_id"]).groupby("thread_id", sort=True):
        recs = g.to_dict("records")
        evs = [
            ThreadEvent(post_id=str(r["post_id"]), author_id=str(r["author_id"]), ts=pd.Timestamp(r["created_at"]).timestamp(),
                        parent_id=None if pd.isna(r.get("parent_id")) else str(r["parent_id"]), risk=float(r.get("risk", 0.0) or 0.0))
            for r in recs
        ]
        feats = thread_features(evs, flag_threshold=flag_threshold)
        tasks.append(
            {
                "data": {
                    "thread": "\n".join(_line(r) for r in recs),
                    "counts": (
                        f"pile_on: {int(feats['pile_on_authors'])} distinct flagged authors at one target in 24 h; "
                        f"repeat_targeting: {int(feats['repeat_days'])} distinct days"
                    ),
                    "thread_id": str(tid),
                    "stratum": recs[0].get("stratum"),
                    "sample_weight": float(recs[0].get("sample_weight", 1.0)),
                }
            }
        )
    return tasks


# ---------------------------------------------------------------------------
# Export parsing
# ---------------------------------------------------------------------------


def _choices(value: Mapping[str, Any]) -> list[str]:
    return [str(c) for c in value.get("choices", [])]


def parse_result(result: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One Label Studio annotation ``result`` list -> a flat record of the config's fields."""
    rec: dict[str, Any] = {"spans": [], "clause": [], "harass_type": [], "target": [], "policy_gap": False, "note": ""}
    for item in result:
        name, value = item.get("from_name"), item.get("value", {})
        if name == "rationale":
            rec["spans"].append([int(value.get("start", 0)), int(value.get("end", 0))])
        elif name in ("hate3_hate", "hate3_offensive", "hate3_normal", "toxic"):
            ch = _choices(value)
            rec[name] = float(ch[0]) if ch else math.nan
        elif name in ("harass_type", "target", "clause"):
            rec[name] = _choices(value)
        elif name == "severity":
            ch = _choices(value)
            rec["severity"] = int(ch[0]) if ch else None
        elif name == "confidence":
            rec["confidence"] = int(value.get("rating", 0)) or None
        elif name == "policy_gap":
            rec["policy_gap"] = bool(_choices(value))
        elif name == "note":
            rec["note"] = " ".join(value.get("text", []))
        elif name in ("pile_on", "repeat_targeting"):
            ch = _choices(value)
            rec[name] = ch[0] if ch else None
    return rec


def _normalise_hate3(rec: dict[str, Any]) -> dict[str, float] | None:
    raw = [rec.get(f"hate3_{c}", math.nan) for c in HATE3_LABELS]
    if any(math.isnan(v) for v in raw):
        return None
    total = sum(raw)
    if total <= 0:
        return None
    return {c: v / total for c, v in zip(HATE3_LABELS, raw, strict=True)}


def check_record(rec: Mapping[str, Any]) -> list[str]:
    """Tool checks from guidelines section 11 (reported, not enforced, on export)."""
    problems: list[str] = []
    dist = rec.get("hate3")
    pick = max(dist, key=dist.get) if dist else None
    positive = (pick in ("hate", "offensive")) or (rec.get("toxic", 0.0) or 0.0) >= 0.5 or bool(rec.get("harass_type"))
    if positive and not [c for c in rec.get("clause", []) if c[0] in "HROC"]:
        problems.append("positive label without a clause")
    if pick in ("hate", "offensive") and not rec.get("spans"):
        problems.append("empty rationale on hate/offensive")
    conf = rec.get("confidence")
    needs_note = (conf is not None and conf <= 3) or any(c.startswith("E") for c in rec.get("clause", []))
    if needs_note and not rec.get("note"):
        problems.append("note required")
    return problems


def parse_export(tasks: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Label Studio JSON export -> (reply records, thread records), one per annotator and item.
    Cancelled (skipped) annotations are dropped."""
    replies: list[dict[str, Any]] = []
    threads: list[dict[str, Any]] = []
    for task in tasks:
        data = dict(task.get("data", {}))
        for ann in task.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            rec = parse_result(ann.get("result", []))
            rec["annotator"] = pseudonymise_annotator(ann.get("completed_by"))
            if "pile_on" in rec or "repeat_targeting" in rec:
                threads.append(
                    {
                        "thread_id": str(data.get("thread_id")),
                        "annotator": rec["annotator"],
                        "pile_on": rec.get("pile_on"),
                        "repeat_targeting": rec.get("repeat_targeting"),
                        "confidence": rec.get("confidence"),
                        "note": rec.get("note", ""),
                    }
                )
                continue
            rec["hate3"] = _normalise_hate3(rec)
            rec["problems"] = check_record(rec)
            rec["data"] = data
            rec["post_id"] = str(data.get("post_id"))
            rec["thread_id"] = str(data.get("thread_id"))
            replies.append(rec)
    return replies, threads


# ---------------------------------------------------------------------------
# Aggregation into the own-corpus format
# ---------------------------------------------------------------------------


def _hard_pick(dists: list[dict[str, float]]) -> str:
    picks = [max(d, key=d.get) for d in dists]
    counts = Counter(picks).most_common()
    if not counts:
        return "undecided"
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return "undecided"
    return counts[0][0]


def aggregate_replies(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    by_post: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_post[r["post_id"]].append(r)
    rows: list[dict[str, Any]] = []
    for pid, recs in by_post.items():
        data = recs[0]["data"]
        dists = [r["hate3"] for r in recs if r.get("hate3")]
        tox = [float(r["toxic"]) for r in recs if not math.isnan(float(r.get("toxic", math.nan)))]
        sev = [r["severity"] for r in recs if r.get("severity") is not None]
        soft_tox = float(np.mean(tox)) if tox else math.nan
        votes = [int(t >= 0.5) for t in tox]
        row = {
            "thread_id": str(data.get("thread_id")),
            "post_id": pid,
            "parent_id": data.get("parent_id"),
            "author_id": data.get("author_id"),
            "target_id": data.get("target_id"),
            "created_at": pd.Timestamp(data.get("created_at")),
            "text": data.get("text", ""),
            "stratum": data.get("stratum"),
            "sample_weight": float(data.get("sample_weight", 1.0) or 1.0),
            "n_annotators": len(recs),
            "toxic": soft_tox,
            "label": int(sum(votes) * 2 > len(votes)) if votes else 0,
            **{f"hate3_{c}": float(np.mean([d[c] for d in dists])) if dists else math.nan for c in HATE3_LABELS},
            "hate3_hard": _hard_pick(dists),
            **{f"harass_{t}": float(np.mean([t in r.get("harass_type", []) for r in recs])) for t in HARASS_TYPES},
            "severity_mean": float(np.mean(sev)) if sev else math.nan,
            "n_problems": int(sum(len(r.get("problems", [])) for r in recs)),
            "annotations": json.dumps(
                [{k: v for k, v in r.items() if k not in ("data", "post_id", "thread_id")} for r in recs], default=str
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_threads(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    by_thread: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_thread[r["thread_id"]].append(r)
    rows = []
    for tid, recs in by_thread.items():
        pile = [r.get("pile_on") == "yes" for r in recs]
        rep = [r.get("repeat_targeting") == "yes" for r in recs]
        session = [a or b for a, b in zip(pile, rep, strict=True)]
        rows.append(
            {
                "thread_id": tid,
                "thread_pile_on": float(np.mean(pile)),
                "thread_repeat_targeting": float(np.mean(rep)),
                "thread_watch": float(np.mean([("watch" in (r.get("pile_on"), r.get("repeat_targeting"))) for r in recs])),
                "thread_label": int(sum(session) * 2 > len(session)),
                "thread_n_annotators": len(recs),
            }
        )
    return pd.DataFrame(rows, columns=["thread_id", "thread_pile_on", "thread_repeat_targeting", "thread_watch", "thread_label", "thread_n_annotators"])


def build_corpus(tasks: Sequence[Mapping[str, Any]], roots: pd.DataFrame | None = None) -> pd.DataFrame:
    """Own-corpus frame from a Label Studio export (reply and thread tasks may be mixed).

    ``roots`` optionally adds the unlabelled root posts (columns as ``sampled_posts``) so the
    thread structure is complete; roots get ``label`` 0 and ``n_annotators`` 0.
    """
    replies, threads = parse_export(tasks)
    df = aggregate_replies(replies)
    if roots is not None and len(roots):
        extra = roots[~roots["post_id"].isin(df["post_id"])].copy() if len(df) else roots.copy()
        extra = extra.assign(toxic=0.0, label=0, n_annotators=0)
        keep = [c for c in df.columns if c in extra.columns] if len(df) else list(extra.columns)
        df = pd.concat([df, extra[keep]], ignore_index=True)
        for col in ("stratum", "sample_weight"):  # roots inherit their thread's sampling stratum
            if col in df.columns:
                df[col] = df.groupby("thread_id")[col].transform(lambda s: s.ffill().bfill())
    th = aggregate_threads(threads)
    if len(df):
        df = df.merge(th, on="thread_id", how="left")
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
        df = df.sort_values(["thread_id", "created_at", "post_id"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------


def agreement_table(replies: Sequence[Mapping[str, Any]], threads: Sequence[Mapping[str, Any]] = ()) -> pd.DataFrame:
    """Krippendorff's alpha per head (``head, level, alpha, target, meets_target, n_units``)."""

    def units(values: Iterable[tuple[str, Any]]) -> list[list[Any]]:
        by: dict[str, list[Any]] = defaultdict(list)
        for unit, v in values:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            by[unit].append(v)
        return list(by.values())

    specs: list[tuple[str, str, list[list[Any]]]] = [
        ("hate3", "nominal", units((r["post_id"], max(r["hate3"], key=r["hate3"].get) if r.get("hate3") else None) for r in replies)),
        ("toxic", "nominal", units((r["post_id"], None if math.isnan(float(r.get("toxic", math.nan))) else int(float(r["toxic"]) >= 0.5)) for r in replies)),
        ("toxic_soft", "interval", units((r["post_id"], float(r.get("toxic", math.nan))) for r in replies)),
        ("severity", "ordinal", units((r["post_id"], r.get("severity")) for r in replies)),
        ("severity_interval", "interval", units((r["post_id"], r.get("severity")) for r in replies)),
        *[
            (f"harass_{t}", "nominal", units((r["post_id"], int(t in r.get("harass_type", []))) for r in replies))
            for t in HARASS_TYPES
        ],
        ("pile_on", "nominal", units((r["thread_id"], r.get("pile_on")) for r in threads)),
        ("repeat_targeting", "nominal", units((r["thread_id"], r.get("repeat_targeting")) for r in threads)),
    ]
    rows = []
    for head, level, u in specs:
        a = alpha_from_units(u, level)
        target = ALPHA_TARGETS.get(head)
        rows.append(
            {
                "head": head,
                "level": level,
                "alpha": a,
                "target": target,
                "meets_target": None if target is None or math.isnan(a) else bool(a >= target),
                "n_units": sum(1 for x in u if len(x) >= 2),
            }
        )
    picks = units((r["post_id"], max(r["hate3"], key=r["hate3"].get) if r.get("hate3") else None) for r in replies)
    three = [p for p in picks if len(p) >= 3]
    rate = float(np.mean([len(set(p)) == len(p) for p in three])) if three else math.nan
    rows.append(
        {
            "head": "hate3_all_disagree_rate",
            "level": "share",
            "alpha": rate,
            "target": ALL_DISAGREE_TARGET,
            "meets_target": None if math.isnan(rate) else bool(rate < ALL_DISAGREE_TARGET),
            "n_units": len(three),
        }
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Synthetic Label Studio export (tests and dry runs)
# ---------------------------------------------------------------------------


def synthetic_export(corpus: pd.DataFrame, seed: int = 0) -> list[dict[str, Any]]:
    """Label Studio-shaped export built from a synthetic own corpus (``eval.own_corpus``):
    each reply's ``annotations`` JSON becomes one annotation per annotator, plus thread tasks."""
    rng = np.random.default_rng(seed)
    tasks: list[dict[str, Any]] = []
    users = {}
    for r in corpus.to_dict("records"):
        if r["parent_id"] is None or (isinstance(r["parent_id"], float) and math.isnan(r["parent_id"])):
            continue
        anns = []
        for a in json.loads(r["annotations"]):
            uid = users.setdefault(a["annotator"], 100 + len(users))
            tox = float(a["toxic"])
            pick = a["hate3"]
            result: list[dict[str, Any]] = [
                {"from_name": f"hate3_{c}", "to_name": "text", "type": "choices", "value": {"choices": ["1" if c == pick else "0"]}}
                for c in HATE3_LABELS
            ]
            result += [
                {"from_name": "toxic", "to_name": "text", "type": "choices", "value": {"choices": [f"{tox:g}"]}},
                {"from_name": "harass_type", "to_name": "text", "type": "choices", "value": {"choices": a["harass_type"]}},
                {"from_name": "target", "to_name": "text", "type": "choices", "value": {"choices": ["none"]}},
                {"from_name": "severity", "to_name": "text", "type": "choices", "value": {"choices": [str(a["severity"])]}},
                {"from_name": "confidence", "to_name": "text", "type": "rating", "value": {"rating": int(a["confidence"])}},
            ]
            if tox >= 0.5:
                result.append({"from_name": "clause", "to_name": "text", "type": "choices", "value": {"choices": ["R1"]}})
                result.append(
                    {"from_name": "rationale", "to_name": "text", "type": "labels", "value": {"start": 0, "end": 8, "labels": ["rationale"]}}
                )
            anns.append({"completed_by": uid, "was_cancelled": False, "result": result})
        if rng.random() < 0.02:
            anns.append({"completed_by": 999, "was_cancelled": True, "result": []})
        data = {k: (pd.Timestamp(v).isoformat() if k == "created_at" else v) for k, v in r.items()
                if k in ("thread_id", "post_id", "parent_id", "author_id", "target_id", "created_at", "text", "stratum", "sample_weight")}
        tasks.append({"id": len(tasks) + 1, "data": data, "annotations": anns})
    for tid, g in corpus.groupby("thread_id"):
        first = g.iloc[0]
        n = int(first.get("n_annotators", 3))
        pile_yes = int(round(float(first["thread_pile_on"]) * n))
        rep_yes = int(round(float(first["thread_repeat_targeting"]) * n))
        anns = []
        for j in range(n):
            anns.append(
                {
                    "completed_by": 100 + j,
                    "result": [
                        {"from_name": "pile_on", "to_name": "thread", "type": "choices", "value": {"choices": ["yes" if j < pile_yes else "no"]}},
                        {"from_name": "repeat_targeting", "to_name": "thread", "type": "choices", "value": {"choices": ["yes" if j < rep_yes else "no"]}},
                        {"from_name": "confidence", "to_name": "thread", "type": "rating", "value": {"rating": 4}},
                    ],
                }
            )
        tasks.append({"id": len(tasks) + 1, "data": {"thread_id": tid, "thread": "", "counts": ""}, "annotations": anns})
    return tasks


def synthetic_store_payloads(n_threads: int = 120, seed: int = 0, start: datetime | None = None) -> list[dict[str, Any]]:
    """``ModerationResult``-shaped payloads for sampler tests: threads with replies, bands and spans."""
    from eval.own_corpus import make_synthetic_corpus

    corpus = make_synthetic_corpus(n_threads=n_threads, seed=seed, start=start or datetime(2027, 3, 1, tzinfo=UTC))
    out = []
    for r in corpus.to_dict("records"):
        risky = "[insult]" in r["text"]
        band = "auto_label" if risky else ("escalate" if "[maybe]" in r["text"] else "pass")
        out.append(
            {
                "post": {
                    "post_id": r["post_id"],
                    "author_id": r["author_id"],
                    "text": r["text"],
                    "created_at": (pd.Timestamp(r["created_at"]) + timedelta(seconds=0)).isoformat(),
                    "reply_parent": r["parent_id"],
                    "reply_root": f"{r['thread_id']}-p0" if r["parent_id"] else None,
                    "parent_author_id": r["target_id"],
                },
                "router": {"band": band, "score": 0.95 if risky else 0.05},
                "score": {"rationale": [{"start": 0, "end": 8, "score": 0.9}] if risky else []},
                "signals": [],
            }
        )
    return out


__all__ = [
    "ALL_DISAGREE_TARGET",
    "ALPHA_TARGETS",
    "REPLY_CONFIG",
    "STRATUM_SHARES",
    "THREAD_CONFIG",
    "aggregate_replies",
    "aggregate_threads",
    "agreement_table",
    "build_corpus",
    "check_record",
    "interleave_by_risk",
    "load_store_posts",
    "parse_export",
    "parse_result",
    "posts_from_results",
    "pseudonymise_annotator",
    "reply_tasks",
    "sampled_posts",
    "stratified_sample",
    "synthetic_export",
    "synthetic_store_payloads",
    "thread_summary",
    "thread_tasks",
]
