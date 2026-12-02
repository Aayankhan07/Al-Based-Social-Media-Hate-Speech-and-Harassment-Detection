"""Tests for the Phase 0 baseline additions: scorer mapping, MLflow flattening,
local Jigsaw loading and the baseline table renderer. No network, no model downloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import baseline_scorers, datasets, tracking
from eval.baselines import PUBLISHED, render_table
from eval.gates import GateResult


def test_record_mapping_is_a_distribution() -> None:
    rec = baseline_scorers._record(
        0, "m", toxic=0.9, hate=0.6, harass={"insult": 0.7, "threat": 0.1}, latency_ms=1.0
    )
    total = sum(rec.hate3.values())
    assert total == pytest.approx(1.0)
    assert rec.hate3["hate"] > rec.hate3["normal"]
    assert rec.harass_type["insult"] == pytest.approx(0.7)
    assert rec.harass_type["sexual_harassment"] == 0.0
    clean = baseline_scorers._record(1, "m", toxic=0.02, hate=0.01, harass={}, latency_ms=1.0)
    assert max(clean.hate3, key=clean.hate3.get) == "normal"


def test_detoxify_scorer_maps_labels_without_loading_a_model() -> None:
    scorer = baseline_scorers.DetoxifyScorer()
    scorer._model = object()  # skip loading
    scorer._labels = ["toxicity", "severe_toxicity", "obscene", "identity_attack", "insult", "threat", "sexual_explicit"]
    scorer._probs = lambda texts: np.array([[0.95, 0.2, 0.1, 0.8, 0.6, 0.05, 0.0]] * len(texts))  # type: ignore[method-assign]
    [rec] = scorer.score_texts(["x"])
    assert rec.model_version == "detoxify:unbiased"
    assert rec.toxic == pytest.approx(0.95)
    assert max(rec.hate3, key=rec.hate3.get) == "hate"
    assert rec.harass_type["identity_attack"] == pytest.approx(0.8)


def test_omni_scorer_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("HHD_OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        baseline_scorers.OmniModerationScorer()


def test_flatten_metrics_drops_nan_and_prefixes_gate() -> None:
    r = GateResult(2, "functional", metrics={"accuracy": 0.7, "bad": float("nan"), "none": None}, passed=False)
    assert tracking.flatten_metrics([r]) == {"g2_accuracy": 0.7, "g2_passed": 0.0}


def test_log_run_writes_local_mlflow_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mlflow")
    monkeypatch.setattr(tracking, "MLRUNS_DIR", tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    artifact = tmp_path / "note.txt"
    artifact.write_text("x", encoding="utf-8")
    run_id = tracking.log_run("t", {"a": 1}, {"m": 0.5}, artifacts=[artifact], experiment="hhd-test")
    assert run_id
    assert (tmp_path / "mlflow.db").exists()
    assert list((tmp_path / "artifacts").rglob("note.txt"))


def test_civil_identity_prefers_local_jigsaw_files(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "comment_text": ["a", "b", "c"],
            "toxicity": [0.9, 0.1, 0.6],
            "muslim": [1.0, None, None],
            "black": [None, None, 0.5],
        }
    )
    frame.to_parquet(tmp_path / "train.parquet")
    df = datasets.load_civil_comments_identity(data_dir=str(tmp_path))
    assert list(df["text"]) == ["a", "c"]  # row "b" has no identity annotation
    assert list(df["label"]) == [1, 1]


def test_render_table_compares_with_published() -> None:
    meta = {"date": "2026-12-02", "max_rows": 10, "seed": 0, "manifest_hash": "abc", "policy_version": "p"}
    row = {"scorer_key": "hf", "scorer": "hf:x", "hatexplain_card_macro_f1": 0.83, "davidson_card_macro_f1": 0.70}
    md = render_table([row, {"scorer_key": "omni", "scorer": "omni", "error": "no key"}], meta)
    ref = PUBLISHED["hf"]["hatexplain_card_macro_f1"]
    assert f"| hf:x | hatexplain_card_macro_f1 | 0.830 | {ref:.3f} |" in md
    assert "| hf:x | davidson_card_macro_f1 | 0.700 | 0.925 | -0.225 | False |" in md
    assert "omni: skipped (no key)" in md
