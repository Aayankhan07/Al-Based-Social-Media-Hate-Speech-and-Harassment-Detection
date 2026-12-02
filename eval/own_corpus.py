"""Own Bluesky thread corpus: parquet schema, validation and a synthetic stand-in.

The real corpus (docs/05-data-plan.md section 5) does not exist until ethics approval and
four weeks of Phase 3 threads. Every tool that will consume it (Gate 5, the annotation
export, Krippendorff's alpha) is written against the schema below and exercised now on
``make_synthetic_corpus``, which produces placeholder texts with the ``hhd.testing`` markers
(``[insult]``, ``[maybe]``) instead of real abuse.

One row per post (root or reply), soft labels kept:

==========================  ===============================================================
column                      meaning
==========================  ===============================================================
thread_id                   root post id of the reply thread
post_id, parent_id          post and parent (``None`` for the root)
author_id, target_id        pseudonymous author; target = author of the parent post
created_at                  UTC timestamp
text                        de-identified text
stratum                     sampling stratum A (random), B (score-boosted), C (structure-boosted)
sample_weight               inverse inclusion probability of the thread's stratum
n_annotators                annotators who labelled the post
toxic                       soft label: mean of the annotators' toxic probabilities
label                       hard toxic label (majority of annotators)
hate3_hate/offensive/normal soft hate3 distribution (mean of annotator distributions)
hate3_hard                  majority hate3 name, or ``undecided`` when all annotators differ
harass_<type>               share of annotators who set each harass_type bit
severity_mean               mean annotator severity (0 to 3)
thread_pile_on              share of annotators confirming ``pile_on`` for the thread
thread_repeat_targeting     share of annotators confirming ``repeat_targeting``
thread_label                session label: majority over annotators of (pile_on or repeat)
annotations                 JSON list of the raw per-annotator records (disagreement kept)
==========================  ===============================================================
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from hhd.schemas import HARASS_TYPES

REQUIRED_COLUMNS: tuple[str, ...] = (
    "thread_id",
    "post_id",
    "parent_id",
    "author_id",
    "created_at",
    "text",
    "toxic",
    "label",
)
SOFT_COLUMNS: tuple[str, ...] = (
    "hate3_hate",
    "hate3_offensive",
    "hate3_normal",
    *(f"harass_{t}" for t in HARASS_TYPES),
    "severity_mean",
    "thread_pile_on",
    "thread_repeat_targeting",
    "thread_label",
)
OPTIONAL_COLUMNS: tuple[str, ...] = (
    "target_id",
    "stratum",
    "sample_weight",
    "n_annotators",
    "hate3_hard",
    "annotations",
)
STRATA: tuple[str, ...] = ("A", "B", "C")


def validate(df: pd.DataFrame) -> list[str]:
    """Problems with an own-corpus frame (empty list when it is usable)."""
    problems = [f"missing column {c!r}" for c in REQUIRED_COLUMNS if c not in df.columns]
    if problems:
        return problems
    if df["post_id"].duplicated().any():
        problems.append("duplicate post_id")
    if not df["toxic"].between(0, 1).all():
        problems.append("toxic outside [0, 1]")
    if not df["label"].isin([0, 1]).all():
        problems.append("label not 0/1")
    known = set(df["post_id"])
    dangling = df["parent_id"].notna() & ~df["parent_id"].isin(known)
    if dangling.any():
        problems.append(f"{int(dangling.sum())} parent_id values not in the corpus (partial threads)")
    if "stratum" in df.columns and not df["stratum"].isin(STRATA).all():
        problems.append("stratum outside A/B/C")
    return problems


# ---------------------------------------------------------------------------
# Synthetic stand-in
# ---------------------------------------------------------------------------

_FILLER = (
    "I read the report differently, the numbers look fine to me",
    "Has anyone checked the original source for this?",
    "Fair point, though the timeline seems off",
    "Thanks for sharing, this is useful context",
    "I disagree, but I see where you are coming from",
    "Could you link the study you mentioned?",
    "This thread is getting long, good discussion though",
    "Not sure that follows from what was said above",
)
# Thread types: (name, share, stratum)
_TYPES: tuple[tuple[str, float, str], ...] = (
    ("benign", 0.62, "A"),
    ("heated", 0.20, "B"),
    ("pile_on", 0.10, "C"),
    ("repeat", 0.08, "C"),
)
# Inverse inclusion probabilities for the illustrative strata (boosted strata are over-sampled).
_STRATUM_WEIGHT = {"A": 50.0, "B": 10.0, "C": 2.0}


def _thread_posts(kind: str, tid: str, rng: np.random.Generator, t0: datetime, pool: list[str]) -> list[dict]:
    root_author = f"u{rng.integers(10_000, 99_999)}"
    posts = [{"post_id": f"{tid}-p0", "parent_id": None, "author_id": root_author, "created_at": t0, "toxic_true": 0,
              "text": str(rng.choice(_FILLER))}]

    def add(author: str, parent: dict, dt_h: float, toxic: bool) -> dict:
        text = str(rng.choice(_FILLER))
        if toxic:
            text = f"[insult] {text}"
        elif rng.random() < 0.05:
            text = f"[maybe] {text}"
        p = {
            "post_id": f"{tid}-p{len(posts)}",
            "parent_id": parent["post_id"],
            "author_id": author,
            "created_at": posts[-1]["created_at"] + timedelta(hours=dt_h),
            "toxic_true": int(toxic),
            "text": text,
        }
        posts.append(p)
        return p

    n = int(rng.integers(5, 16))
    if kind == "benign":
        for _ in range(n):
            add(str(rng.choice(pool)), posts[int(rng.integers(0, len(posts)))], float(rng.exponential(1.5)), rng.random() < 0.04)
    elif kind == "heated":
        a, b = str(rng.choice(pool)), str(rng.choice(pool))
        add(a, posts[0], 0.5, False)
        hot = set(rng.choice(np.arange(1, n), size=int(rng.integers(1, 3)), replace=False).tolist())
        for i in range(1, n):
            add(b if i % 2 else a, posts[-1], float(rng.exponential(0.7)), i in hot)
    elif kind == "pile_on":
        attackers = [str(x) for x in rng.choice(pool, size=int(rng.integers(5, 9)), replace=False)]
        for a in attackers:
            add(a, posts[0], float(rng.exponential(0.6)), rng.random() < 0.9)
        for _ in range(max(0, n - len(attackers))):
            add(str(rng.choice(pool)), posts[int(rng.integers(0, len(posts)))], float(rng.exponential(1.0)), False)
    elif kind == "repeat":
        harasser = str(rng.choice(pool))
        for _ in range(int(rng.integers(3, 5))):
            add(harasser, posts[0], float(rng.uniform(24, 60)), True)
            for _ in range(int(rng.integers(0, 3))):
                add(str(rng.choice(pool)), posts[int(rng.integers(0, len(posts)))], float(rng.exponential(1.0)), False)
    else:
        raise ValueError(kind)
    return posts


def make_synthetic_corpus(
    n_threads: int = 300, seed: int = 0, n_annotators: int = 3, noise: float = 0.1, start: datetime | None = None
) -> pd.DataFrame:
    """Synthetic own-corpus frame with simulated annotator disagreement (``noise`` flip rate)."""
    rng = np.random.default_rng(seed)
    start = start or datetime(2027, 3, 1, tzinfo=UTC)
    pool = [f"u{i:05d}" for i in range(400)]
    names = [t[0] for t in _TYPES]
    shares = np.array([t[1] for t in _TYPES])
    strata = {t[0]: t[2] for t in _TYPES}
    rows: list[dict] = []
    for i in range(n_threads):
        kind = str(rng.choice(names, p=shares / shares.sum()))
        tid = f"t{i:04d}"
        posts = _thread_posts(kind, tid, rng, start + timedelta(hours=7 * i), pool)
        author_of = {p["post_id"]: p["author_id"] for p in posts}
        thread_true = {"pile_on": int(kind == "pile_on"), "repeat_targeting": int(kind == "repeat")}
        thread_votes = [
            {k: int(v) ^ int(rng.random() < noise * 0.5) for k, v in thread_true.items()} for _ in range(n_annotators)
        ]
        pile = float(np.mean([v["pile_on"] for v in thread_votes]))
        rep = float(np.mean([v["repeat_targeting"] for v in thread_votes]))
        session = [int(v["pile_on"] or v["repeat_targeting"]) for v in thread_votes]
        for p in posts:
            votes = [int(p["toxic_true"]) ^ int(rng.random() < noise) for _ in range(n_annotators)]
            ann = [
                {
                    "annotator": f"ann{j + 1}",
                    "toxic": v,
                    "hate3": "offensive" if v else "normal",
                    "harass_type": ["insult"] if v else [],
                    "severity": 2 if v else 0,
                    "confidence": int(rng.integers(3, 6)),
                }
                for j, v in enumerate(votes)
            ]
            soft = float(np.mean(votes))
            rows.append(
                {
                    "thread_id": tid,
                    "post_id": p["post_id"],
                    "parent_id": p["parent_id"],
                    "author_id": p["author_id"],
                    "target_id": author_of.get(p["parent_id"]) if p["parent_id"] else None,
                    "created_at": p["created_at"],
                    "text": p["text"],
                    "stratum": strata[kind],
                    "sample_weight": _STRATUM_WEIGHT[strata[kind]],
                    "n_annotators": n_annotators,
                    "toxic": soft,
                    "label": int(soft > 0.5),
                    "hate3_hate": 0.0,
                    "hate3_offensive": soft,
                    "hate3_normal": 1.0 - soft,
                    "hate3_hard": "offensive" if soft > 0.5 else "normal",
                    **{f"harass_{t}": (soft if t == "insult" else 0.0) for t in HARASS_TYPES},
                    "severity_mean": 2.0 * soft,
                    "thread_pile_on": pile,
                    "thread_repeat_targeting": rep,
                    "thread_label": int(np.mean(session) > 0.5),
                    "annotations": json.dumps(ann),
                    "synthetic_kind": kind,
                }
            )
    return pd.DataFrame(rows)


__all__ = ["OPTIONAL_COLUMNS", "REQUIRED_COLUMNS", "SOFT_COLUMNS", "STRATA", "make_synthetic_corpus", "validate"]


def make_synthetic_cga(n_pairs: dict[str, int] | None = None, seed: int = 0) -> pd.DataFrame:
    """CGA-CMV-shaped utterances (the columns ``scripts/download_datasets.py`` writes) for tests.

    Each pair has one derailing and one calm conversation. Derailing ones get ``[insult]`` markers
    in the prefix more often and faster back-and-forth replies, so the fake scorer and the thread
    features both carry some signal; the final comment of a derailing conversation is the attack.
    """
    rng = np.random.default_rng(seed)
    n_pairs = n_pairs or {"train": 60, "val": 25, "test": 25}
    rows: list[dict] = []
    t0 = 1_440_000_000
    for split, n in n_pairs.items():
        for i in range(n):
            for awry in (True, False):
                cid = f"{split}-{i:03d}-{int(awry)}"
                speakers = [f"s{rng.integers(0, 500)}" for _ in range(2 + int(rng.integers(0, 3)))]
                n_utt = int(rng.integers(3, 9))
                ts = t0 + i * 100_000
                prev = None
                for j in range(n_utt):
                    last = j == n_utt - 1
                    toxic = (awry and (last or rng.random() < 0.35)) or (not awry and rng.random() < 0.08)
                    text = str(rng.choice(_FILLER))
                    rows.append(
                        {
                            "utterance_id": f"{cid}-u{j}",
                            "conversation_id": cid,
                            "speaker": speakers[j % len(speakers)],
                            "reply_to": prev,
                            "timestamp": ts,
                            "text": f"[insult] {text}" if toxic else text,
                            "score": int(rng.integers(0, 20)),
                            "top_level_comment": f"{cid}-u0",
                            "pair_id": f"{split}-{i:03d}-{int(not awry)}",
                            "has_removed_comment": awry,
                            "split": split,
                        }
                    )
                    prev = f"{cid}-u{j}"
                    ts += int(rng.exponential(600 if awry else 3600)) + 1
    return pd.DataFrame(rows)


__all__ += ["make_synthetic_cga"]
