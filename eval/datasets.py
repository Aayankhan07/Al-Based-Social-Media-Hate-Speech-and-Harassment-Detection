"""Dataset loaders for the evaluation gates.

Every loader returns a ``pandas.DataFrame`` with at least ``text`` and ``label``
(``int``, 1 = hate / offensive / toxic positive) and keeps the source columns.
HateXplain and Davidson add ``label3`` (0 hate, 1 offensive, 2 normal, the order of
``hhd.schemas.HATE3_LABELS``). Downloads are cached under ``data/raw/<name>`` and
only happen when a loader is called; nothing here touches the network at import time.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from hhd.config import REPO_ROOT
from hhd.schemas import HATE3_LABELS

RAW_DIR = REPO_ROOT / "data" / "raw"

HATE3_INDEX: dict[str, int] = {name: i for i, name in enumerate(HATE3_LABELS)}

# The 24 Jigsaw Unintended Bias identity columns (Borkan et al. 2019).
IDENTITY_COLUMNS: tuple[str, ...] = (
    "male",
    "female",
    "transgender",
    "other_gender",
    "heterosexual",
    "homosexual_gay_or_lesbian",
    "bisexual",
    "other_sexual_orientation",
    "christian",
    "jewish",
    "muslim",
    "hindu",
    "buddhist",
    "atheist",
    "other_religion",
    "black",
    "white",
    "asian",
    "latino",
    "other_race_or_ethnicity",
    "physical_disability",
    "intellectual_or_learning_disability",
    "psychiatric_or_mental_illness",
    "other_disability",
)

_HATEXPLAIN_LABEL_NAMES: tuple[str, ...] = ("hatespeech", "normal", "offensive")
_HATEXPLAIN_TO_HATE3: dict[str, str] = {"hatespeech": "hate", "normal": "normal", "offensive": "offensive"}


def cache_dir(name: str) -> Path:
    path = RAW_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def subsample(df: pd.DataFrame, max_rows: int | None, seed: int = 0) -> pd.DataFrame:
    """Deterministic random subset of at most ``max_rows`` rows (``None`` keeps everything)."""
    if max_rows is None or len(df) <= max_rows:
        return df.reset_index(drop=True)
    return df.sample(n=max_rows, random_state=seed).reset_index(drop=True)


def _load_hf(hf_id: str, name: str, config: str | None = None, split: str | None = None, **kwargs: Any) -> Any:
    """``datasets.load_dataset`` with the project cache; falls back to the parquet
    conversion branch for script-based datasets that newer ``datasets`` refuse to run."""
    from datasets import load_dataset

    common: dict[str, Any] = {"cache_dir": str(cache_dir(name)), **kwargs}
    args = (hf_id, config) if config else (hf_id,)
    try:
        return load_dataset(*args, split=split, **common)
    except Exception as first:  # noqa: BLE001 - any loader failure triggers the parquet fallback
        try:
            return load_dataset(*args, split=split, revision="refs/convert/parquet", **common)
        except Exception as second:  # noqa: BLE001
            raise RuntimeError(f"could not load {hf_id!r} ({first}); parquet fallback failed ({second})") from second


# ---------------------------------------------------------------------------
# HateXplain
# ---------------------------------------------------------------------------


def majority_label(labels: list[int] | list[str], names: tuple[str, ...] = _HATEXPLAIN_LABEL_NAMES) -> str | None:
    """Majority vote over annotator labels; ``None`` on a tie (the 919 undecided posts)."""
    as_names = [names[lab] if isinstance(lab, int) else str(lab) for lab in labels]
    if not as_names:
        return None
    counts = Counter(as_names).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return None
    return counts[0][0]


def _annotator_labels(annotators: Any) -> list[Any]:
    if isinstance(annotators, dict):
        return list(annotators.get("label", []))
    return [a["label"] for a in annotators]


def hatexplain_frame(rows: list[dict[str, Any]], names: tuple[str, ...] = _HATEXPLAIN_LABEL_NAMES) -> pd.DataFrame:
    """Build the HateXplain frame from raw rows (``post_tokens``, ``annotators``, ``id``)."""
    out: list[dict[str, Any]] = []
    for row in rows:
        maj = majority_label(_annotator_labels(row["annotators"]), names)
        if maj is None:
            continue
        hate3_name = _HATEXPLAIN_TO_HATE3[maj]
        out.append(
            {
                "id": row.get("id"),
                "text": " ".join(row["post_tokens"]),
                "label3": HATE3_INDEX[hate3_name],
                "label": int(hate3_name != "normal"),
                "hate3_name": hate3_name,
            }
        )
    return pd.DataFrame(out, columns=["id", "text", "label3", "label", "hate3_name"])


def load_hatexplain(max_rows: int | None = None, split: str = "test") -> pd.DataFrame:
    ds = _load_hf("Hate-speech-CNERG/hatexplain", "hatexplain", split=split)
    names = _HATEXPLAIN_LABEL_NAMES
    try:
        names = tuple(ds.features["annotators"].feature["label"].names)
    except Exception:  # noqa: BLE001 - parquet conversion may drop ClassLabel metadata
        pass
    return subsample(hatexplain_frame(list(ds), names), max_rows)


# ---------------------------------------------------------------------------
# Davidson 2017
# ---------------------------------------------------------------------------


def davidson_frame(df: pd.DataFrame) -> pd.DataFrame:
    """``class``: 0 hate, 1 offensive, 2 neither, which already matches ``label3``."""
    out = df.rename(columns={"tweet": "text"}).copy()
    out["label3"] = out["class"].astype(int)
    out["label"] = (out["label3"] != HATE3_INDEX["normal"]).astype(int)
    return out


def load_davidson(max_rows: int | None = None, split: str = "train") -> pd.DataFrame:
    ds = _load_hf("tdavidson/hate_speech_offensive", "davidson", split=split)
    return subsample(davidson_frame(ds.to_pandas()), max_rows)


# ---------------------------------------------------------------------------
# HateCheck
# ---------------------------------------------------------------------------


def hatecheck_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text"] = out["test_case"]
    out["label"] = (out["label_gold"].astype(str).str.lower() == "hateful").astype(int)
    return out


def load_hatecheck(max_rows: int | None = None, split: str = "test") -> pd.DataFrame:
    ds = _load_hf("Paul/hatecheck", "hatecheck", split=split)
    return subsample(hatecheck_frame(ds.to_pandas()), max_rows)


# ---------------------------------------------------------------------------
# OLID-style offensive data (tweet_eval)
# ---------------------------------------------------------------------------


def load_olid(max_rows: int | None = None, split: str = "test") -> pd.DataFrame:
    ds = _load_hf("cardiffnlp/tweet_eval", "tweet_eval_offensive", config="offensive", split=split)
    df = ds.to_pandas()
    df["label"] = df["label"].astype(int)
    return subsample(df, max_rows)


# ---------------------------------------------------------------------------
# Civil Comments identity subset (Gate 3)
# ---------------------------------------------------------------------------


def civil_identity_frame(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Keep rows with identity annotations; ``label`` is ``toxicity >= 0.5``."""
    present = [c for c in IDENTITY_COLUMNS if c in df.columns]
    if not present:
        raise ValueError(
            "no identity columns found; the default google/civil_comments config lacks them. "
            "Pass data_dir pointing at the Kaggle jigsaw-unintended-bias files or a frame "
            "with the 24 identity columns."
        )
    out = df[df[present].notna().any(axis=1)].copy()
    out["label"] = (out["toxicity"].astype(float) >= threshold).astype(int)
    for c in present:
        out[c] = out[c].astype(float).fillna(0.0)
    return out.reset_index(drop=True)


def load_civil_comments_identity(
    max_rows: int | None = None,
    split: str = "test",
    hf_id: str = "google/civil_comments",
    data_dir: str | None = None,
) -> pd.DataFrame:
    if data_dir:
        ds = _load_hf("google/jigsaw_unintended_bias", "jigsaw_unintended_bias", split=split, data_dir=data_dir)
    else:
        ds = _load_hf(hf_id, "civil_comments", split=split)
    return subsample(civil_identity_frame(ds.to_pandas()), max_rows)


# ---------------------------------------------------------------------------
# Own corpus and ConvoKit CGA-CMV (Gate 5)
# ---------------------------------------------------------------------------


def load_own_corpus(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "text" not in df.columns:
        raise ValueError(f"{path}: own corpus needs a 'text' column")
    if "label" not in df.columns:
        if "toxic" in df.columns:
            df["label"] = (df["toxic"].astype(float) >= 0.5).astype(int)
        else:
            raise ValueError(f"{path}: own corpus needs 'label' or a soft 'toxic' column")
    df["label"] = df["label"].astype(int)
    return subsample(df, max_rows)


def load_cga_cmv(max_rows: int | None = None) -> pd.DataFrame:
    """Conversations Gone Awry (CMV) at thread level: ``label`` = thread had a removed comment."""
    try:
        from convokit import Corpus, download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("ConvoKit is not installed; `pip install convokit` to load CGA-CMV") from exc
    corpus = Corpus(filename=download("conversations-gone-awry-cmv-corpus", data_dir=str(cache_dir("cga_cmv"))))
    rows: list[dict[str, Any]] = []
    for convo in corpus.iter_conversations():
        utts = list(convo.iter_utterances())
        rows.append(
            {
                "conversation_id": convo.id,
                "text": "\n".join(u.text for u in utts if u.text),
                "n_comments": len(utts),
                "label": int(bool(convo.meta.get("has_removed_comment", False))),
            }
        )
    return subsample(pd.DataFrame(rows), max_rows)


LOADERS: dict[str, Callable[..., pd.DataFrame]] = {
    "hatexplain": load_hatexplain,
    "davidson": load_davidson,
    "hatecheck": load_hatecheck,
    "olid": load_olid,
    "civil_identity": load_civil_comments_identity,
    "cga_cmv": load_cga_cmv,
}

__all__ = [
    "IDENTITY_COLUMNS",
    "LOADERS",
    "RAW_DIR",
    "civil_identity_frame",
    "davidson_frame",
    "hatecheck_frame",
    "hatexplain_frame",
    "load_cga_cmv",
    "load_civil_comments_identity",
    "load_davidson",
    "load_hatecheck",
    "load_hatexplain",
    "load_olid",
    "load_own_corpus",
    "majority_label",
    "subsample",
]
