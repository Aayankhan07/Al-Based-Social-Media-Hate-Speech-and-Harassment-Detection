"""Unit tests for scripts/build_training_set.py and scripts/download_datasets.py (no network)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bts = _load("build_training_set")
dl = _load("download_datasets")


# ---------------------------------------------------------------------------
# HateXplain
# ---------------------------------------------------------------------------


def _hx_row(labels, targets, rationales, tokens):
    return {
        "id": "x",
        "post_tokens": tokens,
        "annotators": {"label": labels, "annotator_id": [1, 2, 3], "target": targets},
        "rationales": rationales,
    }


def test_hatexplain_majority_vote_and_targets():
    # labels: 0 hatespeech, 1 normal, 2 offensive
    df = pd.DataFrame(
        [
            _hx_row(
                [0, 0, 2],
                [["African"], ["African", "Women"], ["African"]],
                [[1, 1, 0], [1, 0, 0], [0, 1, 0]],
                ["[hate]", "[group]", "people"],
            ),
            _hx_row([1, 1, 1], [["None"], ["None"], ["None"]], [], ["nice", "day"]),
            _hx_row([0, 1, 2], [["Jewish"], ["None"], ["Jewish"]], [], ["[maybe]", "thing"]),
        ]
    )
    out = bts.map_hatexplain(df, "train")
    assert list(out["hate3"]) == ["hate", "normal", None]
    assert out.loc[0, "target"] == ["race_ethnicity"]  # Women only named by one of three
    assert out.loc[1, "target"] == ["none"]
    assert out.loc[2, "target"] == ["religion"]  # undecided label, but a majority target still counts
    assert out.loc[0, "harass_type"] == ["identity_attack"]
    assert out.loc[1, "harass_type"] == []
    assert out.loc[2, "harass_type"] is None
    assert out.loc[0, "toxic"] == 1.0 and out.loc[1, "toxic"] == 0.0
    assert out.loc[1, "severity"] == 0 and pd.isna(out.loc[0, "severity"])
    # majority rationale: tokens 0 and 1 marked by 2/3, token 2 by none -> one span over "[hate] [group]"
    text = out.loc[0, "text"]
    spans = out.loc[0, "rationale_spans"]
    assert spans == [[0, len("[hate] [group]")]]
    assert text[spans[0][0] : spans[0][1]] == "[hate] [group]"
    assert out.loc[1, "rationale_spans"] is None


def test_hatexplain_rationale_spans_split_tokens():
    spans = bts.hatexplain_rationale_spans(["a", "bb", "c"], [[1, 0, 1], [1, 0, 1], [0, 0, 0]])
    assert spans == [[0, 1], [5, 6]]


# ---------------------------------------------------------------------------
# Davidson / Civil Comments / OLID
# ---------------------------------------------------------------------------


def test_davidson_mapping():
    df = pd.DataFrame({"tweet": ["[hate] x", "[insult] y", "hello"], "class": [0, 1, 2]})
    out = bts.map_davidson(df)
    assert list(out["hate3"]) == ["hate", "offensive", "normal"]
    assert list(out["toxic"]) == [1.0, 1.0, 0.0]
    assert out.loc[0, "harass_type"] == ["identity_attack"]
    assert out.loc[1, "harass_type"] is None
    assert out.loc[2, "harass_type"] == []
    assert out.loc[2, "target"] == ["none"] and out.loc[0, "target"] is None


def test_civil_comments_mapping():
    df = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "toxicity": [0.9, 0.2, 0.6, 0.7],
            "severe_toxicity": [0.6, 0.0, 0.0, 0.0],
            "obscene": [0.0, 0.0, 0.0, 0.0],
            "threat": [0.1, 0.0, 0.0, 0.8],
            "insult": [0.8, 0.0, 0.3, 0.0],
            "identity_attack": [0.0, 0.0, 0.7, 0.0],
            "sexual_explicit": [0.9, 0.0, 0.0, 0.0],
        }
    )
    out = bts.map_civil_comments(df, "train")
    assert list(out["toxic"]) == [1.0, 0.0, 1.0, 1.0]
    assert out.loc[0, "harass_type"] == ["insult"]  # sexual_explicit never maps to harassment
    assert out.loc[2, "harass_type"] == ["identity_attack"]
    assert out.loc[3, "harass_type"] == ["threat"]
    assert out.loc[0, "severity"] == 3 and out.loc[3, "severity"] == 3
    assert out.loc[1, "severity"] == 0
    assert pd.isna(out.loc[2, "severity"])
    assert out["hate3"].isna().all() and out["target"].isna().all()


def test_olid_mapping():
    df = pd.DataFrame({"text": ["off", "fine"], "label": [1, 0]})
    out = bts.map_olid(df, "validation")
    assert list(out["toxic"]) == [1.0, 0.0]
    assert out.loc[0, "hate3"] is None and out.loc[1, "hate3"] == "normal"
    assert list(out["split"]) == ["validation", "validation"]


# ---------------------------------------------------------------------------
# Measuring Hate Speech severity quantiles and targets
# ---------------------------------------------------------------------------


def test_severity_quantiles():
    scores = pd.Series(list(range(100)), dtype="float64")
    sev, cuts = bts.severity_from_quantiles(scores)
    assert cuts["q50"] == pytest.approx(49.5)
    assert int((sev == 0).sum()) == 50
    assert int((sev == 1).sum()) == 25
    assert int((sev == 2).sum()) == 15
    assert int((sev == 3).sum()) == 10


def test_measuring_hate_speech_mapping():
    n = 40
    df = pd.DataFrame(
        {
            "comment_id": list(range(n)),
            "text": [f"t{i}" for i in range(n)],
            "hate_speech_score": [i / 10 - 2 for i in range(n)],
            "insult": [4 if i == n - 1 else 0 for i in range(n)],
            "target_race": [i == n - 1 for i in range(n)],
            "target_religion": [False] * n,
            "target_origin": [False] * n,
            "target_gender": [i == 0 for i in range(n)],
            "target_sexuality": [False] * n,
            "target_age": [False] * n,
            "target_disability": [False] * n,
        }
    )
    out = bts.map_measuring_hate_speech(df)
    assert len(out) == n
    assert out.loc[n - 1, "severity"] == 3
    assert out.loc[0, "severity"] == 0
    assert out.loc[n - 1, "target"] == ["race_ethnicity"]
    assert out.loc[0, "target"] == ["gender"]
    assert out.loc[1, "target"] == ["none"]  # low score, no recorded target
    assert out.loc[n - 1, "harass_type"] == ["insult"]
    assert out.loc[0, "harass_type"] is None
    assert out["hate3"].isna().all()


def test_measuring_hate_speech_aggregates_annotations():
    df = pd.DataFrame(
        {
            "comment_id": [1, 1, 2],
            "text": ["same", "same", "other"],
            "hate_speech_score": [2.0, 1.0, -1.0],
            "insult": [3, 4, 0],
            "target_race": [True, False, False],
        }
    )
    out = bts.map_measuring_hate_speech(df)
    assert len(out) == 2
    assert out.loc[0, "target"] == ["race_ethnicity"]  # mean 0.5 >= 0.5


# ---------------------------------------------------------------------------
# DynaHate / SBIC / ToxiGen / Implicit Hate
# ---------------------------------------------------------------------------


def test_dynahate_mapping():
    df = pd.DataFrame(
        {
            "text": ["a", "b", "c"],
            "label": ["hate", "nothate", "hate"],
            "type": ["threatening", "none", "animosity"],
            "target": ["wom", "none", "mus, immig"],
            "split": ["train", "dev", "test"],
        }
    )
    out = bts.map_dynahate(df)
    assert out.loc[0, "harass_type"] == ["identity_attack", "threat"]
    assert out.loc[0, "severity"] == 3 and out.loc[2, "severity"] == 1 and out.loc[1, "severity"] == 0
    assert out.loc[0, "target"] == ["gender"]
    assert out.loc[2, "target"] == ["religion", "nationality_origin"]
    assert out.loc[1, "hate3"] is None and pd.isna(out.loc[1, "toxic"])  # partial not-hate is masked
    assert list(out["split"]) == ["train", "validation", "test"]


def test_sbic_mapping():
    df = pd.DataFrame(
        {
            "post": ["g", "g", "i", "n", "s"],
            "offensiveYN": [1.0, 1.0, 1.0, 0.0, 0.5],
            "whoTarget": [1.0, 1.0, 0.0, None, 1.0],
            "targetMinority": ["black folks", "black folks", "", "", ""],
            "targetCategory": ["race", "race", "", "", ""],
        }
    )
    out = bts.map_sbic(df, "train")
    rows = {r["text"]: r for r in out.to_dict("records")}
    assert rows["g"]["hate3"] == "hate" and rows["g"]["target"] == ["race_ethnicity"]
    assert rows["i"]["hate3"] == "offensive" and rows["i"]["harass_type"] == ["insult"]
    assert rows["n"]["hate3"] == "normal" and rows["n"]["severity"] == 0
    assert rows["s"]["hate3"] is None and rows["s"]["toxic"] == 1.0


def test_toxigen_and_implicit_hate_mapping():
    tox = bts.map_toxigen(
        pd.DataFrame({"text": ["x", "y"], "prompt_label": [1, 0], "target_group": ["lgbtq", "women"]})
    )
    assert tox.loc[0, "hate3"] == "hate" and tox.loc[0, "target"] == ["gender", "sexual_orientation"]
    assert tox.loc[1, "hate3"] is None and tox.loc[1, "target"] == ["none"] and tox.loc[1, "severity"] == 0
    ih = bts.map_implicit_hate(
        pd.DataFrame(
            {
                "post": ["p", "q"],
                "class": ["implicit_hate", "not_hate"],
                "implicit_class": ["threatening", None],
            }
        )
    )
    assert ih.loc[0, "harass_type"] == ["identity_attack", "threat"]
    assert ih.loc[1, "hate3"] is None and ih.loc[1, "severity"] == 0


# ---------------------------------------------------------------------------
# Assembly: dedupe, split, validation, smoke, end-to-end write
# ---------------------------------------------------------------------------


def test_dedupe_by_normalised_text():
    df = bts._frame(
        [
            {"text": "Hello   World", "hate3": "normal", "source": "a"},
            {"text": "hello world", "hate3": "normal", "source": "b"},
            {"text": "other", "hate3": "normal", "source": "a"},
        ]
    )
    out, removed = bts.dedupe(df)
    assert removed == 1 and len(out) == 2
    assert out.loc[0, "source"] == "a"  # first occurrence kept


def test_assign_split_is_author_disjoint_and_respects_published():
    rows = [{"text": f"t{i}", "author": f"a{i % 5}", "split": None} for i in range(200)]
    rows.append({"text": "pub-val", "author": None, "split": "validation"})
    rows.append({"text": "pub-test", "author": None, "split": "test"})
    df = pd.DataFrame(rows)
    split = bts.assign_split(df, val_fraction=0.4)
    by_author = df.assign(split=split).dropna(subset=["author"]).groupby("author")["split"].nunique()
    assert (by_author == 1).all()
    assert split.iloc[-2] == "val" and split.iloc[-1] == "test"
    assert set(split.unique()) >= {"train", "val"}


def test_validate_rejects_bad_vocab():
    df = bts._frame([{"text": "x", "hate3": "rude", "source": "a"}])
    with pytest.raises(ValueError):
        bts.validate(df)


def test_smoke_and_write(tmp_path: Path):
    df = bts.build_smoke(60)
    counts = bts.write_outputs(df, tmp_path)
    assert counts["train"] > 0 and counts["val"] > 0
    train = pd.read_parquet(tmp_path / "train.parquet")
    assert list(train.columns) == bts.OUTPUT_COLUMNS
    assert train["hate3"].dropna().isin(["hate", "offensive", "normal"]).all()
    assert str(train["severity"].dtype) == "Int64"


def test_build_from_raw_folder(tmp_path: Path):
    raw = tmp_path / "raw"
    (raw / "davidson").mkdir(parents=True)
    pd.DataFrame({"tweet": ["[hate] a", "[hate] a", "fine"], "class": [0, 0, 2]}).to_parquet(
        raw / "davidson" / "train.parquet"
    )
    (raw / "hatecheck").mkdir()
    pd.DataFrame({"test_case": ["never"], "label_gold": ["hateful"]}).to_parquet(
        raw / "hatecheck" / "test.parquet"
    )
    df, stats = bts.build(raw)
    assert stats["per_source"] == {"davidson": 3}
    assert stats["duplicates_removed"] == 1
    assert "hatecheck" not in set(df["source"])
    assert "olid" in stats["missing"]


def test_cli_smoke(tmp_path: Path):
    assert bts.main(["--smoke", "--out", str(tmp_path), "--smoke-rows", "30"]) == 0
    assert (tmp_path / "train.parquet").exists() and (tmp_path / "val.parquet").exists()


# ---------------------------------------------------------------------------
# download_datasets (no network)
# ---------------------------------------------------------------------------


def test_download_catalogue_ids_match_docs():
    assert dl.CATALOGUE["hatexplain"].hf_id == "Hate-speech-CNERG/hatexplain"
    assert dl.CATALOGUE["davidson"].hf_id == "tdavidson/hate_speech_offensive"
    assert dl.CATALOGUE["hatecheck"].hf_id == "Paul/hatecheck"
    assert (
        dl.CATALOGUE["olid"].hf_id == "cardiffnlp/tweet_eval" and dl.CATALOGUE["olid"].config == "offensive"
    )
    assert dl.CATALOGUE["civil_comments"].hf_id == "google/civil_comments"
    assert dl.CATALOGUE["measuring_hate_speech"].hf_id == "ucberkeley-dlab/measuring-hate-speech"
    assert dl.CATALOGUE["toxigen"].hf_id == "toxigen/toxigen-data" and dl.CATALOGUE["toxigen"].kind == "gated"
    assert dl.CATALOGUE["sbic"].hf_id == "allenai/social_bias_frames"
    assert dl.CATALOGUE["implicit_hate"].kind == "survey"


def test_download_dry_run_and_parse(capsys):
    assert dl.main(["--dry-run", "--datasets", "hatexplain,toxigen"]) == 0
    out = capsys.readouterr().out
    assert "Hate-speech-CNERG/hatexplain" in out and "gated" in out
    with pytest.raises(SystemExit):
        dl.parse_datasets_arg("nope")
    assert dl.parse_datasets_arg("all") == list(dl.ALL_NAMES)


def test_manifest_roundtrip(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    manifest = dl.load_manifest(manifest_path)
    dl.upsert_entry(manifest, {"name": "b", "rows": 1})
    dl.upsert_entry(manifest, {"name": "a", "rows": 2})
    dl.upsert_entry(manifest, {"name": "b", "rows": 3})
    dl.save_manifest(manifest_path, manifest)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert [e["name"] for e in data["datasets"]] == ["a", "b"]
    assert data["datasets"][1]["rows"] == 3


def test_survey_dataset_skips_without_files(tmp_path: Path, capsys):
    manifest = dl.load_manifest(tmp_path / "m.json")
    status = dl.download_one(dl.CATALOGUE["implicit_hate"], tmp_path, None, manifest)
    assert status == "skipped"
    assert "survey" in capsys.readouterr().out.lower()
    assert manifest["datasets"] == []


def test_survey_dataset_registers_local_tsv(tmp_path: Path):
    folder = tmp_path / "implicit_hate"
    folder.mkdir()
    (folder / "implicit_hate_v1_stg1_posts.tsv").write_text("post\tclass\nhi\tnot_hate\n", encoding="utf-8")
    manifest = dl.load_manifest(tmp_path / "m.json")
    assert dl.download_one(dl.CATALOGUE["implicit_hate"], tmp_path, None, manifest) == "ok"
    entry = manifest["datasets"][0]
    assert entry["name"] == "implicit_hate" and entry["rows"] == 1 and len(entry["sha256"]) == 64
    assert {"name", "hf_id", "rows", "sha256", "downloaded_at", "licence"} <= set(entry)


def test_gated_dataset_skips_without_token(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("gated")

    monkeypatch.setattr(dl, "_load", _boom)
    manifest = dl.load_manifest(tmp_path / "m.json")
    status = dl.download_one(dl.CATALOGUE["toxigen"], tmp_path, None, manifest)
    assert status == "skipped"
    assert "huggingface-cli login" in capsys.readouterr().out
