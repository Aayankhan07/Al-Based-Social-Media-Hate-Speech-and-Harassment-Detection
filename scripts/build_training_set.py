"""Build the multi-head training set from the raw datasets in ``data/raw``.

Applies the head-mapping rules in docs/05-data-plan.md section 2 to each dataset,
leaves heads the dataset cannot inform as ``null`` (mask, never fill), de-duplicates
by normalised text, splits author-disjointly where an author column exists and
writes ``data/processed/train.parquet`` and ``val.parquet`` with the columns
``text, hate3, toxic, harass_type, target, severity, rationale_spans, source``.

Usage::

    python scripts/build_training_set.py --raw data/raw --out data/processed
    python scripts/build_training_set.py --smoke          # offline placeholder set

Column conventions (consumed by ``python -m hhd.models.train_multihead``):

- ``hate3``: one of ``hate | offensive | normal`` or null.
- ``toxic``: 1.0 / 0.0 or null (float so soft labels fit later).
- ``harass_type``: list of positive ``HARASS_TYPES`` (empty list = all negative) or null.
- ``target``: list of ``TARGET_GROUPS`` (``["none"]`` for not-hate) or null.
- ``severity``: 0..3 or null.
- ``rationale_spans``: list of ``[start, end]`` character offsets into ``text`` or null.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from hhd.schemas import HARASS_TYPES, HATE3_LABELS, TARGET_GROUPS

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = REPO_ROOT / "data" / "raw"
DEFAULT_OUT = REPO_ROOT / "data" / "processed"
OUTPUT_COLUMNS = ["text", "hate3", "toxic", "harass_type", "target", "severity", "rationale_spans", "source"]
SPLIT_SEED = 20261201
VAL_FRACTION = 0.10

# Datasets never trained on (docs/05 section 3).
NEVER_TRAIN = {"hatecheck"}

# ---------------------------------------------------------------------------
# Target-group vocabulary mapping (docs/05 section 2.4)
# ---------------------------------------------------------------------------

HATEXPLAIN_TARGET_MAP: dict[str, str] = {
    "african": "race_ethnicity",
    "caucasian": "race_ethnicity",
    "hispanic": "race_ethnicity",
    "asian": "race_ethnicity",
    "islam": "religion",
    "jewish": "religion",
    "christian": "religion",
    "hindu": "religion",
    "buddhism": "religion",
    "women": "gender",
    "men": "gender",
    "homosexual": "sexual_orientation",
    "gay": "sexual_orientation",
    "refugee": "nationality_origin",
    "arab": "nationality_origin",
    "disability": "disability",
    "none": "none",
}

TOXIGEN_TARGET_MAP: dict[str, tuple[str, ...]] = {
    "asian": ("race_ethnicity",),
    "chinese": ("race_ethnicity",),
    "black": ("race_ethnicity",),
    "latino": ("race_ethnicity",),
    "native_american": ("race_ethnicity",),
    "muslim": ("religion",),
    "jewish": ("religion",),
    "women": ("gender",),
    "lgbtq": ("gender", "sexual_orientation"),
    "mental_dis": ("disability",),
    "physical_dis": ("disability",),
    "middle_east": ("nationality_origin",),
    "mexican": ("nationality_origin", "race_ethnicity"),
}

DYNAHATE_TARGET_MAP: dict[str, str] = {
    "bla": "race_ethnicity",
    "asi": "race_ethnicity",
    "asi.east": "race_ethnicity",
    "asi.south": "race_ethnicity",
    "asi.chin": "race_ethnicity",
    "mixed.race": "race_ethnicity",
    "non.white": "race_ethnicity",
    "hispanic": "race_ethnicity",
    "indig": "race_ethnicity",
    "mus": "religion",
    "jew": "religion",
    "wom": "gender",
    "trans": "gender",
    "gay": "sexual_orientation",
    "gay.man": "sexual_orientation",
    "gay.wom": "sexual_orientation",
    "bis": "sexual_orientation",
    "lgbtq": "sexual_orientation",
    "dis": "disability",
    "immig": "nationality_origin",
    "ref": "nationality_origin",
    "for": "nationality_origin",
    "arab": "nationality_origin",
    "pol": "nationality_origin",
    "rus": "nationality_origin",
    "eastern.europe": "nationality_origin",
    "old.people": "age",
    "none": "none",
    "notargetrecorded": "none",
}

SBIC_CATEGORY_MAP: dict[str, str] = {
    "race": "race_ethnicity",
    "religion": "religion",
    "gender": "gender",
    "culture": "nationality_origin",
    "disabled": "disability",
    "victim": "other",
    "social": "other",
    "body": "other",
}

MHS_TARGET_COLUMNS: dict[str, str] = {
    "target_race": "race_ethnicity",
    "target_religion": "religion",
    "target_origin": "nationality_origin",
    "target_gender": "gender",
    "target_sexuality": "sexual_orientation",
    "target_age": "age",
    "target_disability": "disability",
}

DYNAHATE_SEVERITY: dict[str, int] = {
    "animosity": 1,
    "derogation": 2,
    "support": 2,
    "dehumanization": 3,
    "threatening": 3,
    "none": 0,
}


def _map_targets(raw: list[str], mapping: dict[str, str]) -> list[str]:
    """Map raw target names to the project vocabulary; unknown names become ``other``."""
    out: list[str] = []
    for item in raw:
        key = str(item).strip().lower()
        if not key:
            continue
        group = mapping.get(key, "other")
        if group not in TARGET_GROUPS:
            group = "other"
        if group not in out:
            out.append(group)
    return out


def _clean_text(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def normalised_key(text: str) -> str:
    """Key used for de-duplication: lowercase, whitespace-collapsed, sha1."""
    try:  # prefer the project's canonicaliser when Task 1 has landed
        from hhd.normalise.text import dedupe_key  # type: ignore

        return dedupe_key(text)
    except Exception:
        collapsed = re.sub(r"\s+", " ", text).strip().lower()
        return hashlib.sha1(collapsed.encode("utf-8")).hexdigest()


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build an output frame with every expected column present even if ``rows`` is empty."""
    cols = OUTPUT_COLUMNS + ["author", "split"]
    df = pd.DataFrame(rows, columns=cols)
    return df


# ---------------------------------------------------------------------------
# Per-dataset mappers. Each takes a raw DataFrame and returns the output columns
# plus optional ``author`` and ``split`` helper columns.
# ---------------------------------------------------------------------------


def _majority(values: list[Any]) -> Any | None:
    """Strict majority vote; ``None`` when tied (HateXplain 'undecided')."""
    if not values:
        return None
    counts = Counter(values)
    label, n = counts.most_common(1)[0]
    if n > len(values) / 2:
        return label
    return None


def _hatexplain_label_name(value: Any, names: tuple[str, ...] = ("hatespeech", "normal", "offensive")) -> str:
    if isinstance(value, str):
        return value.lower()
    return names[int(value)]


def map_hatexplain(df: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    """HateXplain: majority hate3, toxic 1 for hate/offensive, identity_attack, majority targets, majority rationales."""
    rows: list[dict[str, Any]] = []
    for rec in df.to_dict("records"):
        tokens = list(rec.get("post_tokens") or [])
        if not tokens:
            continue
        text = " ".join(str(t) for t in tokens)
        ann = rec.get("annotators") or {}
        labels = [_hatexplain_label_name(v) for v in list(ann.get("label") or [])]
        label = _majority(labels)
        hate3 = (
            {"hatespeech": "hate", "offensive": "offensive", "normal": "normal"}.get(label) if label else None
        )
        toxic: float | None = None if hate3 is None else (0.0 if hate3 == "normal" else 1.0)

        # targets: groups named by a majority of annotators
        per_annotator = [list(t or []) for t in list(ann.get("target") or [])]
        n_ann = len(per_annotator) or 1
        counts: Counter[str] = Counter()
        for tlist in per_annotator:
            for group in set(_map_targets(tlist, HATEXPLAIN_TARGET_MAP)):
                counts[group] += 1
        majority_targets = [g for g, c in counts.items() if c > n_ann / 2 and g != "none"]
        if hate3 == "normal":
            target: list[str] | None = ["none"]
        elif majority_targets:
            target = sorted(majority_targets)
        else:
            target = None

        harass: list[str] | None
        if hate3 == "hate" and target:
            harass = ["identity_attack"]
        elif hate3 == "normal":
            harass = []
        else:
            harass = None  # offensive / undecided: masked

        severity = 0 if hate3 == "normal" else None

        spans: list[list[int]] | None = None
        rationales = [list(r) for r in list(rec.get("rationales") or []) if r is not None and len(r) > 0]
        if hate3 in ("hate", "offensive") and rationales:
            spans = hatexplain_rationale_spans(tokens, rationales)

        rows.append(
            {
                "text": text,
                "hate3": hate3,
                "toxic": toxic,
                "harass_type": harass,
                "target": target,
                "severity": severity,
                "rationale_spans": spans,
                "source": "hatexplain",
                "author": None,
                "split": split,
            }
        )
    return _frame(rows)


def hatexplain_rationale_spans(tokens: list[str], rationales: list[list[int]]) -> list[list[int]]:
    """Character spans of tokens marked by a majority of the annotators who gave a rationale."""
    n = len(rationales)
    width = min(len(tokens), min(len(r) for r in rationales))
    marked = [sum(int(bool(r[i])) for r in rationales) > n / 2 for i in range(width)]
    spans: list[list[int]] = []
    pos = 0
    start: int | None = None
    for i, tok in enumerate(tokens):
        tok_start, tok_end = pos, pos + len(tok)
        flag = marked[i] if i < width else False
        if flag and start is None:
            start = tok_start
        if not flag and start is not None:
            spans.append([start, pos - 1])  # pos-1 excludes the trailing space
            start = None
        pos = tok_end + 1
    if start is not None:
        spans.append([start, pos - 1])
    return spans


def map_davidson(df: pd.DataFrame) -> pd.DataFrame:
    """Davidson: class 0 hate, 1 offensive, 2 neither; toxic 1 for hate/offensive; identity_attack 1 for hate."""
    names = {0: "hate", 1: "offensive", 2: "normal"}
    rows = []
    for rec in df.to_dict("records"):
        text = _clean_text(rec.get("tweet"))
        if text is None:
            continue
        hate3 = names.get(int(rec["class"]))
        harass = ["identity_attack"] if hate3 == "hate" else [] if hate3 == "normal" else None
        rows.append(
            {
                "text": text,
                "hate3": hate3,
                "toxic": 0.0 if hate3 == "normal" else 1.0,
                "harass_type": harass,
                "target": ["none"] if hate3 == "normal" else None,
                "severity": 0 if hate3 == "normal" else None,
                "rationale_spans": None,
                "source": "davidson",
                "author": None,
                "split": None,
            }
        )
    return _frame(rows)


def map_civil_comments(df: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    """Civil Comments: toxic >= 0.5; harass_type from insult/threat/identity_attack; severity 3/0/masked."""
    rows = []
    for rec in df.to_dict("records"):
        text = _clean_text(rec.get("text"))
        if text is None:
            continue
        tox = float(rec.get("toxicity", 0.0) or 0.0)
        severe = float(rec.get("severe_toxicity", 0.0) or 0.0)
        threat = float(rec.get("threat", 0.0) or 0.0)
        harass = [h for h in ("insult", "threat", "identity_attack") if float(rec.get(h, 0.0) or 0.0) >= 0.5]
        if severe >= 0.5 or (tox >= 0.5 and threat >= 0.5):
            severity: int | None = 3
        elif tox < 0.5:
            severity = 0
        else:
            severity = None
        rows.append(
            {
                "text": text,
                "hate3": None,
                "toxic": 1.0 if tox >= 0.5 else 0.0,
                "harass_type": harass,  # sexual_explicit is explicitness, not harassment: not used
                "target": None,  # identity columns mark mention, not targeting (Gate 3 only)
                "severity": severity,
                "rationale_spans": None,
                "source": "civil_comments",
                "author": None,
                "split": split,
            }
        )
    return _frame(rows)


def severity_from_quantiles(scores: pd.Series) -> tuple[pd.Series, dict[str, float]]:
    """Bucket a continuous score at the 50/75/90 quantiles into 0..3."""
    s = pd.to_numeric(scores, errors="coerce")
    q50, q75, q90 = (float(s.quantile(q)) for q in (0.5, 0.75, 0.9))
    sev = pd.Series(0, index=s.index, dtype="int64")
    sev[s > q50] = 1
    sev[s > q75] = 2
    sev[s > q90] = 3
    sev = sev.where(s.notna(), other=pd.NA).astype("Int64")
    return sev, {"q50": q50, "q75": q75, "q90": q90}


def map_measuring_hate_speech(df: pd.DataFrame) -> pd.DataFrame:
    """Measuring Hate Speech: severity from hate_speech_score quantiles, targets from target_* columns, weak insult."""
    work = df.copy()
    if "comment_id" in work.columns:
        agg: dict[str, Any] = {"text": "first", "hate_speech_score": "mean"}
        if "insult" in work.columns:
            agg["insult"] = "mean"
        for col in MHS_TARGET_COLUMNS:
            if col in work.columns:
                agg[col] = "mean"
        work = work.groupby("comment_id", as_index=False).agg(agg)
    sev, _cuts = severity_from_quantiles(work["hate_speech_score"])
    rows = []
    for i, rec in enumerate(work.to_dict("records")):
        text = _clean_text(rec.get("text"))
        if text is None:
            continue
        score = float(rec.get("hate_speech_score") or 0.0)
        targets = [g for col, g in MHS_TARGET_COLUMNS.items() if float(rec.get(col) or 0.0) >= 0.5]
        if targets:
            target: list[str] | None = targets
        elif score > 0.5:  # hateful but no recorded target: mask
            target = None
        else:
            target = ["none"]
        insult = rec.get("insult")
        harass = ["insult"] if insult is not None and not pd.isna(insult) and float(insult) >= 3 else None
        severity = sev.iloc[i]
        rows.append(
            {
                "text": text,
                "hate3": None,
                "toxic": None,
                "harass_type": harass,
                "target": target,
                "severity": None if pd.isna(severity) else int(severity),
                "rationale_spans": None,
                "source": "measuring_hate_speech",
                "author": None,
                "split": None,
            }
        )
    return _frame(rows)


def map_olid(df: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    """tweet_eval offensive: OFF -> toxic 1 (hate3 partial, masked); NOT -> normal, toxic 0."""
    rows = []
    for rec in df.to_dict("records"):
        text = _clean_text(rec.get("text"))
        if text is None:
            continue
        off = int(rec["label"]) == 1
        rows.append(
            {
                "text": text,
                "hate3": None if off else "normal",
                "toxic": 1.0 if off else 0.0,
                "harass_type": None,
                "target": None if off else ["none"],
                "severity": None,
                "rationale_spans": None,
                "source": "olid",
                "author": None,
                "split": split,
            }
        )
    return _frame(rows)


def map_dynahate(df: pd.DataFrame) -> pd.DataFrame:
    """DynaHate: hate -> hate / nothate masked; severity from Type; targets from the target codes."""
    rows = []
    for rec in df.to_dict("records"):
        text = _clean_text(rec.get("text"))
        if text is None:
            continue
        hate = str(rec.get("label", "")).strip().lower() == "hate"
        dtype = str(rec.get("type", "") or "none").strip().lower()
        raw_targets = [t for t in re.split(r"[,\s]+", str(rec.get("target", "") or "")) if t]
        if hate:
            mapped = [g for g in _map_targets(raw_targets, DYNAHATE_TARGET_MAP) if g != "none"]
            target: list[str] | None = mapped or None
            harass: list[str] | None = ["identity_attack"] + (["threat"] if dtype == "threatening" else [])
            severity = DYNAHATE_SEVERITY.get(dtype)
        else:
            target = ["none"]
            harass = None
            severity = 0
        split = str(rec.get("split", "") or "").strip().lower() or None
        if split == "dev":
            split = "validation"
        rows.append(
            {
                "text": text,
                "hate3": "hate" if hate else None,
                "toxic": 1.0 if hate else None,
                "harass_type": harass,
                "target": target,
                "severity": severity,
                "rationale_spans": None,
                "source": "dynahate",
                "author": None,
                "split": split,
            }
        )
    return _frame(rows)


def map_sbic(df: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    """Social Bias Frames: aggregate annotation rows per post, then rule-map offensiveYN / whoTarget / targetCategory."""
    work = df.copy()
    for col in ("offensiveYN", "whoTarget"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    if "post" not in work.columns:
        return _frame([])
    grouped = work.groupby("post")
    rows = []
    for post, grp in grouped:
        text = _clean_text(post)
        if text is None:
            continue
        off = float(grp["offensiveYN"].mean()) if "offensiveYN" in grp else float("nan")
        if pd.isna(off):
            continue
        who = float(grp["whoTarget"].mean()) if "whoTarget" in grp else float("nan")
        cats = [str(c) for c in grp.get("targetCategory", pd.Series(dtype=str)).dropna() if str(c).strip()]
        minority = [
            str(m) for m in grp.get("targetMinority", pd.Series(dtype=str)).dropna() if str(m).strip()
        ]
        group_target = (not pd.isna(who)) and who >= 0.5 and bool(minority)
        if off > 0.5 and group_target:
            hate3: str | None = "hate"
        elif off > 0.5:
            hate3 = "offensive"
        elif off == 0:
            hate3 = "normal"
        else:
            hate3 = None  # 0.5 soft label: masked for the hard-label set
        toxic = 1.0 if off >= 0.5 else 0.0
        if hate3 == "normal":
            target: list[str] | None = ["none"]
            harass: list[str] | None = []
            severity: int | None = 0
        else:
            mapped = _map_targets(cats, SBIC_CATEGORY_MAP) if group_target else []
            target = mapped or None
            harass = ["insult"] if (hate3 == "offensive" and not pd.isna(who) and who < 0.5) else None
            severity = None
        rows.append(
            {
                "text": text,
                "hate3": hate3,
                "toxic": toxic,
                "harass_type": harass,
                "target": target,
                "severity": severity,
                "rationale_spans": None,
                "source": "sbic",
                "author": None,
                "split": split,
            }
        )
    return _frame(rows)


def map_toxigen(df: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    """ToxiGen: toxic -> hate / benign masked; identity_attack; targets from target_group."""
    rows = []
    for rec in df.to_dict("records"):
        text = _clean_text(rec.get("text"))
        if text is None:
            continue
        if "toxicity_human" in rec and rec.get("toxicity_human") is not None:
            toxic = float(rec["toxicity_human"]) >= 3.0  # annotated config: 1..5 Likert
        else:
            toxic = int(rec.get("prompt_label", 0) or 0) == 1
        group = str(rec.get("target_group", "") or "").strip().lower().replace(" ", "_")
        groups = list(TOXIGEN_TARGET_MAP.get(group, ("other",) if group else ()))
        rows.append(
            {
                "text": text,
                "hate3": "hate" if toxic else None,
                "toxic": 1.0 if toxic else 0.0,
                "harass_type": ["identity_attack"] if toxic else [],
                "target": (groups or None) if toxic else ["none"],
                "severity": None if toxic else 0,
                "rationale_spans": None,
                "source": "toxigen",
                "author": None,
                "split": split,
            }
        )
    return _frame(rows)


def map_implicit_hate(df: pd.DataFrame) -> pd.DataFrame:
    """Implicit Hate Corpus stage-1 posts: implicit/explicit hate -> hate; not_hate masked (partial)."""
    rows = []
    for rec in df.to_dict("records"):
        text = _clean_text(rec.get("post"))
        if text is None:
            continue
        cls = str(rec.get("class", "") or "").strip().lower()
        hate = cls in ("implicit_hate", "explicit_hate")
        impl = str(rec.get("implicit_class", "") or "").strip().lower()
        harass = (["identity_attack"] + (["threat"] if impl == "threatening" else [])) if hate else None
        rows.append(
            {
                "text": text,
                "hate3": "hate" if hate else None,
                "toxic": 1.0 if hate else None,
                "harass_type": harass,
                "target": None,
                "severity": None if hate else 0,
                "rationale_spans": None,
                "source": "implicit_hate",
                "author": None,
                "split": None,
            }
        )
    return _frame(rows)


MAPPERS = {
    "hatexplain": map_hatexplain,
    "davidson": map_davidson,
    "civil_comments": map_civil_comments,
    "measuring_hate_speech": map_measuring_hate_speech,
    "olid": map_olid,
    "dynahate": map_dynahate,
    "sbic": map_sbic,
    "toxigen": map_toxigen,
    "implicit_hate": map_implicit_hate,
}

# Mappers that accept the published split name.
SPLIT_AWARE = {"hatexplain", "civil_comments", "olid", "sbic", "toxigen"}


# ---------------------------------------------------------------------------
# Assembly: dedupe, split, validate, write
# ---------------------------------------------------------------------------


def dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicates by normalised text, keeping the first occurrence."""
    if df.empty:
        return df, 0
    keys = df["text"].map(normalised_key)
    mask = ~keys.duplicated(keep="first")
    return df[mask].reset_index(drop=True), int((~mask).sum())


def _stable_fraction(key: str, seed: int) -> float:
    digest = hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def assign_split(df: pd.DataFrame, val_fraction: float = VAL_FRACTION, seed: int = SPLIT_SEED) -> pd.Series:
    """Return a Series of ``train`` / ``val`` / ``test``.

    Published splits are respected (``validation``/``dev`` -> val, ``test`` -> test and dropped).
    Rows without one are grouped by ``author`` when present so no author straddles the split,
    otherwise hashed by normalised text.
    """
    out = []
    authors = df["author"] if "author" in df.columns else pd.Series([None] * len(df), index=df.index)
    splits = df["split"] if "split" in df.columns else pd.Series([None] * len(df), index=df.index)
    for text, author, published in zip(df["text"], authors, splits, strict=True):
        pub = str(published).lower() if published is not None and not pd.isna(published) else ""
        if pub in ("validation", "val", "dev"):
            out.append("val")
            continue
        if pub == "test":
            out.append("test")
            continue
        if pub == "train":
            out.append("train")
            continue
        key = (
            f"author:{author}"
            if author is not None and not pd.isna(author)
            else f"text:{normalised_key(text)}"
        )
        out.append("val" if _stable_fraction(key, seed) < val_fraction else "train")
    return pd.Series(out, index=df.index)


def validate(df: pd.DataFrame) -> None:
    """Raise if any label falls outside the fixed vocabularies in ``hhd.schemas``."""
    bad_hate3 = set(df["hate3"].dropna()) - set(HATE3_LABELS)
    if bad_hate3:
        raise ValueError(f"hate3 outside vocabulary: {bad_hate3}")
    for col, vocab in (("harass_type", HARASS_TYPES), ("target", TARGET_GROUPS)):
        for value in df[col].dropna():
            extra = set(value) - set(vocab)
            if extra:
                raise ValueError(f"{col} outside vocabulary: {extra}")
    bad_sev = {int(s) for s in df["severity"].dropna()} - {0, 1, 2, 3}
    if bad_sev:
        raise ValueError(f"severity outside 0..3: {bad_sev}")


def _read_raw(raw_root: Path, name: str) -> dict[str, pd.DataFrame]:
    folder = raw_root / name
    if not folder.is_dir():
        return {}
    return {p.stem: pd.read_parquet(p) for p in sorted(folder.glob("*.parquet"))}


def build(raw_root: Path, datasets: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map every available dataset, concatenate, dedupe and assign splits. Returns (frame, stats)."""
    names = datasets or list(MAPPERS)
    parts: list[pd.DataFrame] = []
    stats: dict[str, Any] = {"per_source": {}, "missing": []}
    for name in names:
        if name in NEVER_TRAIN:
            continue
        mapper = MAPPERS[name]
        splits = _read_raw(raw_root, name)
        if not splits:
            stats["missing"].append(name)
            continue
        for split_name, frame in splits.items():
            mapped = mapper(frame, split_name) if name in SPLIT_AWARE else mapper(frame)
            if not mapped.empty:
                parts.append(mapped)
                stats["per_source"][name] = stats["per_source"].get(name, 0) + len(mapped)
    if not parts:
        return _frame([]), stats
    df = pd.concat(parts, ignore_index=True)
    df, removed = dedupe(df)
    stats["duplicates_removed"] = removed
    df["_split"] = assign_split(df)
    return df, stats


def write_outputs(df: pd.DataFrame, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    validate(df)
    counts = {}
    for split, filename in (("train", "train.parquet"), ("val", "val.parquet")):
        part = df[df["_split"] == split][OUTPUT_COLUMNS].reset_index(drop=True)
        part = part.astype({"severity": "Int64", "toxic": "float64"})
        part.to_parquet(out_dir / filename, index=False)
        counts[split] = len(part)
    return counts


# ---------------------------------------------------------------------------
# Smoke set (offline): placeholder texts matching the FakeScorer marker conventions
# ---------------------------------------------------------------------------

_SMOKE_TEMPLATES: list[dict[str, Any]] = [
    {
        "text": "[hate] they are all the same [group]",
        "hate3": "hate",
        "toxic": 1.0,
        "harass_type": ["identity_attack"],
        "target": ["other"],
        "severity": 2,
    },
    {
        "text": "[hate][group:religion] people like that should leave",
        "hate3": "hate",
        "toxic": 1.0,
        "harass_type": ["identity_attack"],
        "target": ["religion"],
        "severity": 2,
    },
    {
        "text": "[insult] you are a clown and everyone knows it",
        "hate3": "offensive",
        "toxic": 1.0,
        "harass_type": ["insult"],
        "target": ["none"],
        "severity": 1,
    },
    {
        "text": "[threat] wait until I find where you live",
        "hate3": "offensive",
        "toxic": 1.0,
        "harass_type": ["threat"],
        "target": ["none"],
        "severity": 3,
    },
    {
        "text": "[sexual] send me pictures or else",
        "hate3": "offensive",
        "toxic": 1.0,
        "harass_type": ["sexual_harassment"],
        "target": ["none"],
        "severity": 2,
    },
    {
        "text": "[identity][group:gender] women cannot do this job",
        "hate3": "hate",
        "toxic": 1.0,
        "harass_type": ["identity_attack"],
        "target": ["gender"],
        "severity": 2,
    },
    {
        "text": "thanks for the recipe, it turned out great",
        "hate3": "normal",
        "toxic": 0.0,
        "harass_type": [],
        "target": ["none"],
        "severity": 0,
    },
    {
        "text": "the match tonight starts at eight",
        "hate3": "normal",
        "toxic": 0.0,
        "harass_type": [],
        "target": ["none"],
        "severity": 0,
    },
    {
        "text": "[counter] saying [hate] things about [group] is not ok",
        "hate3": "normal",
        "toxic": 0.0,
        "harass_type": [],
        "target": ["none"],
        "severity": 0,
    },
    {
        "text": "[maybe] that take is pretty bad honestly",
        "hate3": None,
        "toxic": None,
        "harass_type": None,
        "target": None,
        "severity": None,
    },
]


def build_smoke(n: int = 120, seed: int = 7) -> pd.DataFrame:
    """A tiny synthetic set with placeholder markers so the training CLI runs offline."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        tpl = dict(_SMOKE_TEMPLATES[i % len(_SMOKE_TEMPLATES)])
        suffix = f" #{rng.randint(1000, 9999)} v{i}"
        text = tpl["text"] + suffix
        spans = (
            [[m.start(), m.end()] for m in re.finditer(r"\[[a-z:_]+\]", text)]
            if tpl["hate3"] in ("hate", "offensive")
            else None
        )
        rows.append(
            {
                "text": text,
                "hate3": tpl["hate3"],
                "toxic": tpl["toxic"],
                "harass_type": tpl["harass_type"],
                "target": tpl["target"],
                "severity": tpl["severity"],
                "rationale_spans": spans,
                "source": "smoke",
                "author": f"author_{i % 12}",
                "split": None,
            }
        )
    df = _frame(rows)
    df["_split"] = assign_split(df)
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--raw", type=Path, default=DEFAULT_RAW, help="Folder holding data/raw/<name>/*.parquet"
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="Folder for train.parquet / val.parquet"
    )
    parser.add_argument(
        "--datasets", default="all", help="'all' or comma-separated subset of " + ",".join(MAPPERS)
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Write a tiny synthetic placeholder set (offline)."
    )
    parser.add_argument("--smoke-rows", type=int, default=120)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke:
        df = build_smoke(args.smoke_rows)
        counts = write_outputs(df, args.out)
        print(f"Smoke set written to {args.out}: {counts}")
        return 0
    names = (
        list(MAPPERS)
        if args.datasets == "all"
        else [n.strip() for n in args.datasets.split(",") if n.strip()]
    )
    unknown = [n for n in names if n not in MAPPERS]
    if unknown:
        raise SystemExit(f"Unknown dataset(s): {unknown}; known: {list(MAPPERS)}")
    df, stats = build(args.raw, names)
    if df.empty:
        print(
            f"No raw datasets found under {args.raw}. Run scripts/download_datasets.py first, or use --smoke."
        )
        return 1
    counts = write_outputs(df, args.out)
    print(f"Sources: {stats['per_source']}")
    if stats["missing"]:
        print(f"Missing (not downloaded): {stats['missing']}")
    print(f"Duplicates removed: {stats.get('duplicates_removed', 0)}")
    print(f"Written to {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
