"""Download the public datasets listed in docs/05-data-plan.md and write a manifest.

Usage::

    python scripts/download_datasets.py --datasets all --out data/raw
    python scripts/download_datasets.py --datasets hatexplain,davidson --max-rows 2000
    python scripts/download_datasets.py --dry-run

Each dataset lands as one parquet file per split under ``data/raw/<name>/`` and
``data/manifest.json`` gains an entry ``{name, hf_id, rows, sha256, downloaded_at, licence}``.
Gated (ToxiGen) and survey-gated (Implicit Hate Corpus) datasets print instructions
and are skipped without failing. HateCheck is downloaded for Gate 2 only and must
never be trained on (docs/05 section 3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data" / "raw"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "manifest.json"

DYNAHATE_URL = (
    "https://raw.githubusercontent.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset/"
    "main/Dynamically%20Generated%20Hate%20Dataset%20v0.2.3.csv"
)
# Kaggle "Jigsaw Unintended Bias in Toxicity Classification" private test set with identity columns.
JIGSAW_BIAS_URL = (
    "https://huggingface.co/datasets/shuttie/jigsaw-unintended-bias/resolve/main/data/test_private_expanded.csv.gz"
)
# The zip that `convokit.download("conversations-gone-awry-cmv-corpus")` fetches; parsed here
# directly so the heavy ConvoKit dependency is not needed.
CGA_CMV_URL = (
    "https://zissou.infosci.cornell.edu/convokit/datasets/conversations-gone-awry-cmv-corpus/"
    "conversations-gone-awry-cmv-corpus.zip"
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    hf_id: str
    licence: str
    config: str | None = None
    kind: str = "hf"  # hf | csv_url | gated | survey | convokit_zip
    data_files: str | None = None
    note: str = ""
    instructions: str = ""
    column_renames: dict[str, str] = field(default_factory=dict)


# Hugging Face ids and licence strings are taken verbatim from docs/05-data-plan.md section 1.
CATALOGUE: dict[str, DatasetSpec] = {
    "hatexplain": DatasetSpec(
        name="hatexplain",
        hf_id="Hate-speech-CNERG/hatexplain",
        licence="cc-by-4.0 tag vs MIT text, unresolved",
    ),
    "davidson": DatasetSpec(
        name="davidson",
        hf_id="tdavidson/hate_speech_offensive",
        licence="'unknown' tag vs MIT text, unresolved",
        note="usernames not anonymised; single split (80/10/10 split happens in build_training_set.py)",
    ),
    "hatecheck": DatasetSpec(
        name="hatecheck",
        hf_id="Paul/hatecheck",
        licence="CC BY 4.0",
        note="Gate 2 test only; never trained on",
    ),
    "olid": DatasetSpec(
        name="olid",
        hf_id="cardiffnlp/tweet_eval",
        config="offensive",
        licence="Undefined; Twitter ToS compliance required; never redistribute text",
    ),
    "civil_comments": DatasetSpec(
        name="civil_comments",
        hf_id="google/civil_comments",
        licence="CC0",
        note="identity columns feed Gate 3 only",
    ),
    "jigsaw_bias": DatasetSpec(
        name="jigsaw_bias",
        hf_id="csv",
        kind="csv_url",
        data_files=JIGSAW_BIAS_URL,
        licence="CC0 (Civil Comments); Kaggle competition files",
        note=(
            "Kaggle jigsaw-unintended-bias test_private_expanded (97k rows, toxicity + the 24 identity "
            "columns) via the shuttie/jigsaw-unintended-bias mirror; Gate 3 fairness test only, never trained on. "
            "Stored as train.parquet because CSV downloads have one split."
        ),
    ),
    "measuring_hate_speech": DatasetSpec(
        name="measuring_hate_speech",
        hf_id="ucberkeley-dlab/measuring-hate-speech",
        licence="CC BY 4.0",
    ),
    "dynahate": DatasetSpec(
        name="dynahate",
        hf_id="csv",
        kind="csv_url",
        data_files=DYNAHATE_URL,
        licence="CC BY 4.0",
        note="GitHub release v0.2.3 (no Hugging Face id)",
    ),
    "toxigen": DatasetSpec(
        name="toxigen",
        hf_id="toxigen/toxigen-data",
        config="annotated",
        kind="gated",
        licence="Not stated anywhere (uncertain)",
        instructions=(
            "ToxiGen is gated. Run `huggingface-cli login` (or set HF_TOKEN), accept the terms on "
            "https://huggingface.co/datasets/toxigen/toxigen-data and optionally fill in the Microsoft "
            "form linked from https://github.com/microsoft/TOXIGEN. Then re-run with "
            "`--datasets toxigen`. Training proceeds with or without it (docs/05 section 9)."
        ),
    ),
    "implicit_hate": DatasetSpec(
        name="implicit_hate",
        hf_id="(none: GitHub survey download)",
        kind="survey",
        licence="MIT",
        instructions=(
            "The Implicit Hate Corpus is behind a short survey. Open https://github.com/SALT-NLP/implicit-hate, "
            "complete the survey, download the zip and unzip it so that "
            "`data/raw/implicit_hate/implicit_hate_v1_stg1_posts.tsv` exists. Re-run this script to register it "
            "in the manifest."
        ),
    ),
    "sbic": DatasetSpec(
        name="sbic",
        hf_id="allenai/social_bias_frames",
        licence="CC BY 4.0",
        note="dataset viewer disabled; fetched with `datasets`",
    ),
    "cga_cmv": DatasetSpec(
        name="cga_cmv",
        hf_id="convokit",
        kind="convokit_zip",
        data_files=CGA_CMV_URL,
        licence="ConvoKit corpus terms (Reddit content; research use); see convokit.cornell.edu",
        note=(
            "ConvoKit conversations-gone-awry-cmv-corpus: 6,842 paired conversations, label = a comment was "
            "removed by r/changemyview moderators under Rule 2. One utterance per row with the corpus's own "
            "train/val/test split; the dependency parses are dropped. Gate 5 only (harassment aggregator), "
            "never used to train the fast tier."
        ),
    ),
}

ALL_NAMES = tuple(CATALOGUE)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def combined_sha256(files: dict[str, str]) -> str:
    """Hash of the sorted per-file hashes so a dataset gets one stable checksum."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(f"{name}:{files[name]}\n".encode())
    return h.hexdigest()


def parse_datasets_arg(value: str) -> list[str]:
    if value.strip() == "all":
        return list(ALL_NAMES)
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [n for n in names if n not in CATALOGUE]
    if unknown:
        raise SystemExit(f"Unknown dataset(s): {', '.join(unknown)}. Known: {', '.join(ALL_NAMES)}")
    return names


def load_manifest(path: Path) -> dict:
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "datasets" in data:
            return data
    return {"version": 1, "datasets": []}


def save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=False)
        fh.write("\n")


def upsert_entry(manifest: dict, entry: dict) -> None:
    entries = [e for e in manifest.get("datasets", []) if e.get("name") != entry["name"]]
    entries.append(entry)
    manifest["datasets"] = sorted(entries, key=lambda e: e["name"])


def make_entry(spec: DatasetSpec, out_dir: Path, rows_per_split: dict[str, int]) -> dict:
    files = {p.name: sha256_file(p) for p in sorted(out_dir.glob("*.parquet"))}
    return {
        "name": spec.name,
        "hf_id": spec.data_files if spec.kind in ("csv_url", "convokit_zip") else spec.hf_id,
        "config": spec.config,
        "rows": int(sum(rows_per_split.values())),
        "rows_per_split": rows_per_split,
        "sha256": combined_sha256(files),
        "files": files,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "licence": spec.licence,
        "note": spec.note,
    }


def describe(spec: DatasetSpec, out_dir: Path, max_rows: int | None) -> str:
    cap = f" (first {max_rows} rows per split)" if max_rows else ""
    if spec.kind == "gated":
        return f"{spec.name}: gated HF dataset {spec.hf_id!r} -> {out_dir}{cap}; needs HF token"
    if spec.kind == "survey":
        return f"{spec.name}: manual survey download; would register files found under {out_dir}"
    if spec.kind == "csv_url":
        return f"{spec.name}: CSV from {spec.data_files} -> {out_dir}{cap}"
    if spec.kind == "convokit_zip":
        cap = f" (first {max_rows} conversations)" if max_rows else ""
        return f"{spec.name}: ConvoKit zip {spec.data_files} -> {out_dir}{cap}"
    cfg = f" config={spec.config!r}" if spec.config else ""
    return f"{spec.name}: load_dataset({spec.hf_id!r}{cfg}) -> {out_dir}{cap}"


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------


def _load(spec: DatasetSpec, max_rows: int | None):
    """Return a ``DatasetDict`` for ``spec``. Imports ``datasets`` lazily so --dry-run needs no network."""
    from datasets import DatasetDict, load_dataset

    token = os.environ.get("HF_TOKEN")
    if spec.kind == "csv_url":
        ds = load_dataset("csv", data_files={"train": spec.data_files})
    else:
        kwargs: dict = {}
        if spec.config:
            kwargs["name"] = spec.config
        if token:
            kwargs["token"] = token
        try:
            ds = load_dataset(spec.hf_id, **kwargs)
        except (
            Exception
        ) as first_err:  # script-based datasets: fall back to the auto-converted parquet branch
            try:
                ds = load_dataset(spec.hf_id, revision="refs/convert/parquet", **kwargs)
            except Exception:
                raise first_err from None
    if not isinstance(ds, DatasetDict):
        ds = DatasetDict({"train": ds})
    if max_rows:
        ds = DatasetDict({k: v.select(range(min(max_rows, len(v)))) for k, v in ds.items()})
    return ds


def _write_splits(ds, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    rows: dict[str, int] = {}
    for split, data in ds.items():
        path = out_dir / f"{split}.parquet"
        data.to_parquet(str(path))
        rows[split] = len(data)
    return rows


def _register_survey_files(spec: DatasetSpec, out_dir: Path, max_rows: int | None) -> dict[str, int] | None:
    """Implicit Hate ships as TSVs; convert any found to parquet so build_training_set can read them."""
    import pandas as pd

    tsvs = sorted(out_dir.glob("*.tsv")) if out_dir.exists() else []
    if not tsvs:
        return None
    rows: dict[str, int] = {}
    for tsv in tsvs:
        frame = pd.read_csv(tsv, sep="\t")
        if max_rows:
            frame = frame.head(max_rows)
        split = tsv.stem
        frame.to_parquet(out_dir / f"{split}.parquet", index=False)
        rows[split] = len(frame)
    return rows


CONVOKIT_UTTERANCE_COLUMNS = (
    "utterance_id",
    "conversation_id",
    "speaker",
    "reply_to",
    "timestamp",
    "text",
    "score",
    "top_level_comment",
    "pair_id",
    "has_removed_comment",
    "split",
)


def parse_convokit_zip(zip_path: Path, max_conversations: int | None = None) -> dict[str, list[dict]]:
    """Read a ConvoKit corpus zip (``conversations.json`` + ``utterances.jsonl``) without ConvoKit.

    Returns ``{split: [utterance rows]}`` with the columns in ``CONVOKIT_UTTERANCE_COLUMNS``.
    Conversation metadata (``pair_id``, ``has_removed_comment``, ``split``) is copied onto every
    utterance; the per-utterance dependency parses are dropped. The archive is only read, never
    extracted, so nothing in it can be executed.
    """
    import zipfile

    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX/")]
        conv_name = next(n for n in names if n.endswith("conversations.json"))
        utt_name = next(n for n in names if n.endswith("utterances.jsonl"))
        conversations = json.loads(zf.read(conv_name))
        keep = sorted(conversations)
        if max_conversations:
            keep = keep[:max_conversations]
        meta = {cid: conversations[cid].get("meta", {}) for cid in keep}
        out: dict[str, list[dict]] = {}
        with zf.open(utt_name) as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                utt = json.loads(raw)
                cid = utt.get("conversation_id")
                if cid not in meta:
                    continue
                m = meta[cid]
                umeta = utt.get("meta") or {}
                split = str(m.get("split") or "train")
                score = umeta.get("score")
                out.setdefault(split, []).append(
                    {
                        "utterance_id": str(utt["id"]),
                        "conversation_id": str(cid),
                        "speaker": str(utt.get("speaker") or ""),
                        "reply_to": None if utt.get("reply-to") is None else str(utt["reply-to"]),
                        "timestamp": int(utt.get("timestamp") or 0),
                        "text": str(utt.get("text") or ""),
                        "score": None if score is None else int(score),
                        "top_level_comment": umeta.get("top_level_comment"),
                        "pair_id": m.get("pair_id"),
                        "has_removed_comment": bool(m.get("has_removed_comment", False)),
                        "split": split,
                    }
                )
    return out


def _download_convokit(spec: DatasetSpec, out_dir: Path, max_rows: int | None) -> dict[str, int]:
    """Fetch the ConvoKit zip (reusing ``out_dir/<name>.zip`` if present), write one parquet per split."""
    import urllib.request

    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{spec.name}.zip"
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".part")
        with urllib.request.urlopen(spec.data_files, timeout=120) as resp, tmp.open("wb") as fh:  # noqa: S310
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        tmp.replace(zip_path)
    by_split = parse_convokit_zip(zip_path, max_conversations=max_rows)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    rows: dict[str, int] = {}
    for split, records in sorted(by_split.items()):
        frame = pd.DataFrame(records, columns=list(CONVOKIT_UTTERANCE_COLUMNS))
        frame.to_parquet(out_dir / f"{split}.parquet", index=False)
        rows[split] = len(frame)
    return rows


def download_one(spec: DatasetSpec, out_root: Path, max_rows: int | None, manifest: dict) -> str:
    """Download one dataset. Returns ``"ok"``, ``"skipped"`` or ``"failed"``."""
    out_dir = out_root / spec.name
    if spec.kind == "convokit_zip":
        try:
            rows = _download_convokit(spec, out_dir, max_rows)
        except Exception as err:  # noqa: BLE001 - report and continue with the other datasets
            print(f"[fail] {spec.name}: {type(err).__name__}: {err}")
            return "failed"
        upsert_entry(manifest, make_entry(spec, out_dir, rows))
        print(f"[ok]   {spec.name}: {sum(rows.values())} utterances -> {out_dir}")
        return "ok"
    if spec.kind == "survey":
        rows = _register_survey_files(spec, out_dir, max_rows)
        if rows is None:
            print(f"[skip] {spec.name}: not downloaded.\n       {spec.instructions}")
            return "skipped"
        upsert_entry(manifest, make_entry(spec, out_dir, rows))
        print(f"[ok]   {spec.name}: registered {sum(rows.values())} rows from local TSV files")
        return "ok"
    if spec.kind == "gated" and not os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import get_token  # type: ignore

            has_token = bool(get_token())
        except Exception:
            has_token = False
        if not has_token:
            print(f"[skip] {spec.name}: no Hugging Face token found.\n       {spec.instructions}")
            return "skipped"
    try:
        ds = _load(spec, max_rows)
    except Exception as err:  # noqa: BLE001 - report and continue with the other datasets
        if spec.kind == "gated":
            print(
                f"[skip] {spec.name}: could not load ({type(err).__name__}: {err}).\n       {spec.instructions}"
            )
            return "skipped"
        print(f"[fail] {spec.name}: {type(err).__name__}: {err}")
        return "failed"
    rows = _write_splits(ds, out_dir)
    upsert_entry(manifest, make_entry(spec, out_dir, rows))
    print(f"[ok]   {spec.name}: {sum(rows.values())} rows -> {out_dir}")
    return "ok"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--datasets",
        default="all",
        help="'all' or a comma-separated subset of: " + ", ".join(ALL_NAMES),
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Cap rows per split (for smoke runs).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Root folder for data/raw/<name>/.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Manifest JSON path.")
    parser.add_argument("--dry-run", action="store_true", help="List what would be downloaded; no network.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    names = parse_datasets_arg(args.datasets)
    out_root: Path = args.out
    if args.dry_run:
        print(f"Dry run. Output root: {out_root}; manifest: {args.manifest}")
        for name in names:
            spec = CATALOGUE[name]
            print("  " + describe(spec, out_root / name, args.max_rows))
            if spec.instructions:
                print("    note: " + spec.instructions)
        return 0

    manifest = load_manifest(args.manifest)
    status: dict[str, str] = {}
    for name in names:
        status[name] = download_one(CATALOGUE[name], out_root, args.max_rows, manifest)
        save_manifest(args.manifest, manifest)
    ok = [n for n, s in status.items() if s == "ok"]
    skipped = [n for n, s in status.items() if s == "skipped"]
    failed = [n for n, s in status.items() if s == "failed"]
    print(f"\nDone. ok={len(ok)} skipped={len(skipped)} failed={len(failed)}; manifest -> {args.manifest}")
    if failed:
        print("Failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
