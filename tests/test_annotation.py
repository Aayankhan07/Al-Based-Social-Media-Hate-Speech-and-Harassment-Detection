"""Annotation tooling: Krippendorff's alpha, Label Studio configs, export, sampler (synthetic data, no network)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from eval import agreement, annotation, own_corpus

REPO_ROOT = Path(__file__).resolve().parents[1]
NAN = float("nan")

# Wikipedia / `krippendorff` package example: 3 coders, 15 units.
WIKI = [
    [NAN, NAN, NAN, NAN, NAN, 3, 4, 1, 2, 1, 1, 3, 3, NAN, 3],
    [1, NAN, 2, 1, 3, 3, 4, 3, NAN, NAN, NAN, NAN, NAN, NAN, NAN],
    [NAN, NAN, 2, 1, 3, 4, 4, NAN, 2, 1, 1, 3, 3, NAN, 4],
]
# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability": 4 coders, 12 units.
K2011 = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, NAN, NAN, NAN],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, NAN, 3],
    [NAN, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, NAN],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, NAN],
]


# ---------------------------------------------------------------------------
# Krippendorff's alpha
# ---------------------------------------------------------------------------


def test_alpha_matches_published_values() -> None:
    assert agreement.krippendorff_alpha(WIKI, "nominal") == pytest.approx(0.691, abs=1e-3)
    assert agreement.krippendorff_alpha(WIKI, "interval") == pytest.approx(0.811, abs=1e-3)
    assert agreement.krippendorff_alpha(K2011, "nominal") == pytest.approx(0.743, abs=1e-3)
    assert agreement.krippendorff_alpha(K2011, "ordinal") == pytest.approx(0.815, abs=1e-3)
    assert agreement.krippendorff_alpha(K2011, "interval") == pytest.approx(0.849, abs=1e-3)


def test_alpha_edge_cases() -> None:
    assert agreement.krippendorff_alpha([[1, 2, 3], [1, 2, 3]], "nominal") == pytest.approx(1.0)
    assert math.isnan(agreement.krippendorff_alpha([[1, 1], [1, 1]]))  # no variation: undefined
    assert math.isnan(agreement.krippendorff_alpha([[1, NAN], [NAN, 2]]))  # nothing pairable
    assert agreement.krippendorff_alpha([["hate", "normal"], ["normal", "hate"]]) < 0
    with pytest.raises(ValueError):
        agreement.krippendorff_alpha(WIKI, "cosine")
    units = agreement.units_from_records(
        [{"u": 1, "v": "a"}, {"u": 1, "v": "a"}, {"u": 2, "v": "b"}, {"u": 2, "v": None}], "u", "v"
    )
    assert units == [["a", "a"], ["b"]]


# ---------------------------------------------------------------------------
# Label Studio configs
# ---------------------------------------------------------------------------


def _names(path: Path) -> set[str]:
    root = ET.parse(path).getroot()
    return {el.get("name") for el in root.iter() if el.get("name")}


def test_label_studio_configs_cover_guideline_fields() -> None:
    reply = _names(annotation.REPLY_CONFIG)
    assert {"text", "context", "rationale", "hate3_hate", "hate3_offensive", "hate3_normal", "toxic", "harass_type",
            "target", "severity", "clause", "confidence", "policy_gap", "note"} <= reply
    thread = _names(annotation.THREAD_CONFIG)
    assert {"thread", "pile_on", "repeat_targeting", "confidence", "note"} <= thread
    root = ET.parse(annotation.REPLY_CONFIG).getroot()
    clauses = {c.get("value") for ch in root.iter("Choices") if ch.get("name") == "clause" for c in ch.iter("Choice")}
    assert len(clauses) == 30 and {"H1", "R6", "O5", "E6", "C8"} <= clauses
    targets = {c.get("value") for ch in root.iter("Choices") if ch.get("name") == "target" for c in ch.iter("Choice")}
    from hhd.schemas import TARGET_GROUPS

    assert targets == set(TARGET_GROUPS)


# ---------------------------------------------------------------------------
# Export parsing and aggregation
# ---------------------------------------------------------------------------


def _ann(user, hate3, toxic, harass=(), severity=0, clause=(), spans=(), conf=4, note="", cancelled=False):
    res = [{"from_name": f"hate3_{k}", "value": {"choices": [str(v)]}} for k, v in hate3.items()]
    res += [
        {"from_name": "toxic", "value": {"choices": [str(toxic)]}},
        {"from_name": "harass_type", "value": {"choices": list(harass)}},
        {"from_name": "severity", "value": {"choices": [str(severity)]}},
        {"from_name": "clause", "value": {"choices": list(clause)}},
        {"from_name": "confidence", "value": {"rating": conf}},
    ]
    res += [{"from_name": "rationale", "value": {"start": s, "end": e, "labels": ["rationale"]}} for s, e in spans]
    if note:
        res.append({"from_name": "note", "value": {"text": [note]}})
    return {"completed_by": user, "was_cancelled": cancelled, "result": res}


def _task(pid, anns, parent="root"):
    data = {"thread_id": "t1", "post_id": pid, "parent_id": parent, "author_id": "u" + pid, "target_id": "op",
            "created_at": "2027-04-05T10:00:00+00:00", "text": "placeholder text", "stratum": "A", "sample_weight": 5.0}
    return {"data": data, "annotations": anns}


def test_parse_export_soft_labels_and_disagreement() -> None:
    off = {"hate": 0, "offensive": 1, "normal": 0}
    norm = {"hate": 0, "offensive": 0, "normal": 1}
    hate = {"hate": 0.75, "offensive": 0.25, "normal": 0}
    tasks = [
        _task("p1", [_ann(1, off, 1, ["insult"], 2, ["R1"], [(0, 5)]), _ann(2, off, 0.75, ["insult"], 2, ["R1"], [(0, 5)]),
                     _ann(3, norm, 0, conf=3), _ann(4, norm, 0, cancelled=True)]),
        _task("p2", [_ann(1, hate, 1, [], 2, ["H1"], [(0, 3)]), _ann(2, off, 1, [], 1, ["O1"], [(0, 3)]),
                     _ann({"id": 9, "email": "x@example.org"}, norm, 0)]),
        {"data": {"thread_id": "t1"}, "annotations": [
            {"completed_by": u, "result": [{"from_name": "pile_on", "value": {"choices": [c]}},
                                           {"from_name": "repeat_targeting", "value": {"choices": ["no"]}}]}
            for u, c in ((1, "yes"), (2, "yes"), (3, "watch"))]},
    ]
    replies, threads = annotation.parse_export(tasks)
    assert len(replies) == 6 and len(threads) == 3  # the cancelled annotation is dropped
    assert all(r["annotator"].startswith("ann-") and "example" not in r["annotator"] for r in replies)
    assert "note required" in replies[2]["problems"]  # confidence 3 without a note
    corpus = annotation.build_corpus(tasks, roots=pd.DataFrame(
        [{"thread_id": "t1", "post_id": "root", "parent_id": None, "author_id": "op", "created_at": pd.Timestamp("2027-04-05T09:00:00Z"), "text": "root"}]))
    assert own_corpus.validate(corpus) == []
    p1 = corpus.set_index("post_id").loc["p1"]
    assert p1["toxic"] == pytest.approx((1 + 0.75 + 0) / 3)
    assert p1["label"] == 1 and p1["harass_insult"] == pytest.approx(2 / 3)
    assert p1["hate3_hard"] == "offensive"
    assert corpus.set_index("post_id").loc["p2", "hate3_hard"] == "undecided"  # all three differ
    assert len(json.loads(p1["annotations"])) == 3  # disagreement kept
    assert corpus["thread_label"].iloc[0] == 1 and corpus["thread_pile_on"].iloc[0] == pytest.approx(2 / 3)
    table = annotation.agreement_table(replies, threads).set_index("head")
    assert table.loc["hate3_all_disagree_rate", "alpha"] == pytest.approx(0.5)
    assert set(annotation.ALPHA_TARGETS) <= set(table.index)


def test_synthetic_export_roundtrip() -> None:
    corpus = own_corpus.make_synthetic_corpus(n_threads=40, seed=3)
    tasks = annotation.synthetic_export(corpus)
    built = annotation.build_corpus(tasks)
    replies = corpus[corpus["parent_id"].notna()]
    assert set(built["post_id"]) == set(replies["post_id"])
    merged = built.set_index("post_id")["toxic"].reindex(replies["post_id"]).to_numpy()
    assert merged == pytest.approx(replies["toxic"].to_numpy())
    reps, threads = annotation.parse_export(tasks)
    table = annotation.agreement_table(reps, threads).set_index("head")
    assert 0 < table.loc["toxic", "alpha"] < 1


# ---------------------------------------------------------------------------
# Sampling and tasks
# ---------------------------------------------------------------------------


def test_stratified_sample_strata_and_weights() -> None:
    posts = annotation.posts_from_results(annotation.synthetic_store_payloads(n_threads=150, seed=2))
    summary = annotation.thread_summary(posts)
    assert summary["eligible"].all()
    sample = annotation.stratified_sample(summary, n_threads=60, seed=0)
    assert not sample["thread_id"].duplicated().any()
    counts = sample["stratum"].value_counts().to_dict()
    assert counts["A"] == 24 and counts["B"] == 24 and counts["C"] <= 12
    a = sample[sample["stratum"] == "A"]
    assert a["sample_weight"].iloc[0] == pytest.approx(summary["eligible_A"].sum() / 24)
    c_ids = set(sample.loc[sample["stratum"] == "C", "thread_id"])
    assert summary.set_index("thread_id").loc[list(c_ids), "boosted_structure"].all()
    again = annotation.stratified_sample(summary, n_threads=60, seed=0)
    assert again.equals(sample)


def test_reply_and_thread_tasks() -> None:
    posts = annotation.posts_from_results(annotation.synthetic_store_payloads(n_threads=20, seed=4))
    sample = annotation.stratified_sample(annotation.thread_summary(posts), n_threads=10)
    sp = annotation.sampled_posts(posts, sample)
    tasks = annotation.reply_tasks(sp)
    assert len(tasks) == int((sp["parent_id"].notna()).sum())
    risks = [t["data"]["risk"] for t in tasks]
    assert risks[0] == max(risks)  # interleaved: highest first, then lowest
    assert risks[1] == min(risks)
    with_pred = [t for t in tasks if "predictions" in t]
    assert with_pred and all(r["from_name"] == "rationale" for t in with_pred for r in t["predictions"][0]["result"])
    assert all(t["data"]["context"] for t in tasks)
    threads = annotation.thread_tasks(sp)
    assert len(threads) == sp["thread_id"].nunique()
    assert "pile_on" in threads[0]["data"]["counts"]


def test_interleave_by_risk() -> None:
    tasks = [{"data": {"risk": r}} for r in (0.1, 0.9, 0.5, 0.2)]
    assert [t["data"]["risk"] for t in annotation.interleave_by_risk(tasks)] == [0.9, 0.1, 0.5, 0.2]


# ---------------------------------------------------------------------------
# Scripts on synthetic data
# ---------------------------------------------------------------------------


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_sample_and_export_scripts(tmp_dir: Path) -> None:
    sampler = _load_script("sample_threads")
    assert sampler.main(["--synthetic", "--n-threads", "40", "--out", str(tmp_dir)]) == 0
    sample_files = list(tmp_dir.glob("sample_*.parquet"))
    assert len(sample_files) == 1
    reply = json.loads(next(tmp_dir.glob("reply_tasks_*.json")).read_text(encoding="utf-8"))
    assert reply and "text" in reply[0]["data"]
    exporter = _load_script("export_annotations")
    out = tmp_dir / "own.parquet"
    assert exporter.main(["--synthetic", "--out", str(out)]) == 0
    df = pd.read_parquet(out)
    assert {"toxic", "label", "annotations", "thread_label"} <= set(df.columns)
    assert out.with_suffix(".agreement.csv").exists()
    assert exporter.main(["--out", str(out)]) == 2  # neither --export nor --synthetic
