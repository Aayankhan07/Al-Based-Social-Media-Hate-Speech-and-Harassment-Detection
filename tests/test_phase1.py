"""Phase 1 data and training helpers: Civil Comments cap, augmentation, sampling
temperature, class weights and threshold calibration. No network, no model downloads."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hhd.models.train_multihead import class_weights_from, source_sampling_weights

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bts = _load_script("build_training_set")
cal = _load_script("calibrate_thresholds")


def _rows(source: str, n: int, toxic_every: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [f"{source} text number {i} with some words" for i in range(n)],
            "hate3": [None] * n,
            "toxic": [1.0 if i % toxic_every == 0 else 0.0 for i in range(n)],
            "source": [source] * n,
        }
    )


def test_cap_source_keeps_toxic_share_and_other_sources() -> None:
    df = pd.concat([_rows("civil_comments", 1000, 10), _rows("olid", 50, 2)], ignore_index=True)
    out = bts.cap_source(df, "civil_comments", cap=200, toxic_share=0.5, seed=0)
    civ = out[out["source"] == "civil_comments"]
    assert len(civ) == 200
    assert (civ["toxic"] >= 0.5).sum() == 100  # 100 toxic available, half the cap
    assert (out["source"] == "olid").sum() == 50


def test_augment_copies_positives_without_rationales() -> None:
    train = pd.DataFrame(
        {
            "text": ["these people are all the same and should leave now"] * 20 + ["a normal friendly post here"] * 20,
            "hate3": ["hate"] * 20 + ["normal"] * 20,
            "toxic": [1.0] * 20 + [0.0] * 20,
            "harass_type": [None] * 40,
            "target": [["religion"]] * 20 + [["none"]] * 20,
            "severity": [None] * 40,
            "rationale_spans": [[[0, 5]]] * 20 + [None] * 20,
            "source": ["hatexplain"] * 40,
        }
    )
    extra = bts.augment(train, seed=1)
    assert len(extra) >= 15
    assert extra["rationale_spans"].isna().all()
    assert set(extra["hate3"]) == {"hate"}
    kinds = {s.split("+")[1] for s in extra["source"]}
    assert "eda" in kinds
    assert kinds <= {"eda", *bts.AUGMENT_TRANSFORMS}


def test_holdout_is_never_in_held_out_list_of_augment_transforms() -> None:
    from eval.data.adversarial_transforms import TRANSFORMS

    held_out = set(TRANSFORMS) - set(bts.AUGMENT_TRANSFORMS)
    assert {"typo", "char_deletion", "punctuation"} <= held_out


def test_source_sampling_weights_temperature() -> None:
    sources = pd.Series(["big"] * 900 + ["small"] * 100 + ["small+eda"] * 0)
    w = source_sampling_weights(sources, 0.5)
    p_big = w[:900].sum() / w.sum()
    assert p_big == pytest.approx(30 / (30 + 10), rel=1e-6)  # sqrt(900) : sqrt(100)
    uniform = source_sampling_weights(sources, 0.0)
    assert uniform[:900].sum() / uniform.sum() == pytest.approx(0.5)


def test_class_weights_inverse_frequency_clipped() -> None:
    frame = pd.DataFrame(
        {
            "hate3": ["hate"] * 5 + ["offensive"] * 45 + ["normal"] * 950,
            "toxic": [1.0] * 50 + [0.0] * 950,
            "severity": [np.nan] * 1000,
            "harass_type": [None] * 1000,
            "target": [None] * 1000,
        }
    )
    w = class_weights_from(frame)
    assert w["hate3"][0] == 5.0  # rare class clipped at 5
    assert w["hate3"][2] == 0.5  # common class clipped at 0.5
    assert w["toxic"] == [5.0]
    assert "severity" not in w


def test_pick_thresholds_orders_and_hits_targets() -> None:
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(500), np.zeros(1500)].astype(int)
    s = np.clip(np.r_[rng.normal(0.8, 0.12, 500), rng.normal(0.2, 0.12, 1500)], 0, 1)
    t = cal.pick_thresholds(s, y)
    assert 0 < t["low"] <= t["high"] <= t["strict"] < 1
    assert (y[s >= t["low"]].sum() / y.sum()) >= 0.98
    assert y[s >= t["high"]].mean() >= 0.95


def test_feedback_mapping_uses_reviewer_label() -> None:
    recs = [
        {"text": "[threat] watch your back", "label": {"category": "harassment", "policy_clause": "R2", "severity": 3}},
        {"text": "counter speech post", "label": {"category": "none", "policy_clause": "E1"}},
        {"text": "slur at group", "label": {"category": "hate", "policy_clause": "H2", "target": ["religion"], "severity": 2}},
        {"text": "pile on reply", "label": {"category": "harassment", "policy_clause": "R5"}},
    ]
    df = bts.map_feedback(recs)
    assert df.loc[0, "harass_type"] == ["threat"] and df.loc[0, "hate3"] is None
    assert df.loc[1, "hate3"] == "normal" and df.loc[1, "toxic"] == 0.0
    assert df.loc[2, "hate3"] == "hate" and df.loc[2, "target"] == ["religion"]
    assert df.loc[3, "toxic"] == 1.0 and df.loc[3, "harass_type"] is None
    assert set(df["source"]) == {"feedback"}


def test_harmful_labels_prefers_hate3() -> None:
    frame = pd.DataFrame({"hate3": ["normal", "offensive", None, None], "toxic": [1.0, 0.0, 0.7, np.nan]})
    y = cal.harmful_labels(frame)
    assert y.iloc[0] == 0 and y.iloc[1] == 1 and y.iloc[2] == 1 and np.isnan(y.iloc[3])


def test_normaliser_folds_stretched_words_to_dictionary_spelling() -> None:
    from hhd.normalise.text import normalise_text

    assert normalise_text("you are disguuusting") == "you are disgusting"
    assert normalise_text("we shoullld go") == "we should go"
    assert normalise_text("so goood") == "so good"
    assert normalise_text("kill them all") == "kill them all"  # real doubles untouched
