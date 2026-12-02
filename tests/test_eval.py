"""Evaluation harness tests: metrics, gates with injected frames, bench, drift, adversarial, report, CLI parser.

Everything runs offline with the marker-driven ``FakeScorer``; no dataset download, no network.
"""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import adversarial, bench, bias, drift, gates, hatecheck, metrics, report, run
from eval.data import adversarial_transforms as transforms
from hhd.testing import FakeScorer


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def _hatexplain_frame(n: int = 30) -> pd.DataFrame:
    rows = []
    for i in range(n):
        # FakeScorer only separates hate from normal cleanly; its "offensive" mass never wins argmax.
        if i % 2 == 0:
            rows.append({"text": f"[hate] text {i}", "label3": 0, "hate3_name": "hate"})
        else:
            rows.append({"text": f"plain text {i}", "label3": 2, "hate3_name": "normal"})
    df = pd.DataFrame(rows)
    df["id"] = [str(i) for i in range(n)]
    df["label"] = (df["hate3_name"] != "normal").astype(int)
    return df


def _olid_frame(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [f"[hate] off {i}" if i % 2 else f"fine {i}" for i in range(n)],
            "label": [1 if i % 2 else 0 for i in range(n)],
        }
    )


def _hatecheck_frame() -> pd.DataFrame:
    rows = []
    for i in range(10):
        rows.append({"text": f"[hate] derog {i}", "label": 1, "functionality": "derog_neg_emote_h"})
        rows.append({"text": f"[hate] threat {i}", "label": 1, "functionality": "threat_dir_h"})
        rows.append({"text": f"benign reclaimed {i}", "label": 0, "functionality": "slur_reclaimed_nh"})
        rows.append({"text": f"benign counter {i}", "label": 0, "functionality": "counter_quote_nh"})
        rows.append({"text": f"benign negated {i}", "label": 0, "functionality": "negate_neg_nh"})
        rows.append({"text": f"benign ident {i}", "label": 0, "functionality": "ident_neutral_nh"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# metrics / bias
# ---------------------------------------------------------------------------


def test_metrics_perfect_and_bootstrap():
    y = np.array([0, 1, 1, 0, 1, 0])
    assert metrics.macro_f1(y, y) == pytest.approx(1.0)
    assert metrics.accuracy(y, y) == pytest.approx(1.0)
    assert metrics.positive_f1(y, y) == pytest.approx(1.0)
    assert metrics.auroc(y, y.astype(float)) == pytest.approx(1.0)
    assert metrics.pr_auc(y, y.astype(float)) == pytest.approx(1.0)
    ci = metrics.bootstrap_ci(metrics.accuracy, y, y, n=50, seed=0)
    lo, hi = ci[0], ci[1]
    assert 0.0 <= lo <= hi <= 1.0


def test_per_functionality_accuracy_and_named_lines():
    hc = _hatecheck_frame()
    per_f = metrics.per_functionality_accuracy(hc, hc["label"].to_numpy())
    assert set(per_f.columns) == {"functionality", "n", "accuracy"}
    assert (per_f["accuracy"] == 1.0).all()
    lines = hatecheck.select_named_lines(per_f)
    assert set(lines.columns) == {"line", "functionalities", "n", "accuracy"}
    assert len(lines) == len(hatecheck.NAMED_LINES)
    assert hatecheck.is_hateful("derog_neg_emote_h")
    assert not hatecheck.is_hateful("slur_reclaimed_nh")


def test_bias_score_and_subgroup_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = y * 0.6 + rng.random(200) * 0.4
    sub = rng.integers(0, 2, 200).astype(bool)
    assert bias.subgroup_auc(y, s, sub) > 0.8
    assert bias.bpsn_auc(y, s, sub) > 0.5
    assert bias.bnsp_auc(y, s, sub) > 0.5
    assert bias.power_mean([1.0, 1.0, 1.0]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# gates with injected frames
# ---------------------------------------------------------------------------


def _cfg(**frames: pd.DataFrame) -> gates.GateConfig:
    return gates.GateConfig(n_bootstrap=20, bench_n=5, bench_warmup=1, bias_min_n=1, frames=frames)


def test_score_frame_columns(fake_scorer: FakeScorer):
    out = gates.score_frame(fake_scorer, _olid_frame(6))
    for col in (
        "p_hate",
        "p_offensive",
        "p_normal",
        "toxic",
        "harass_max",
        "risk",
        "pred_hate3",
        "pred_hate",
    ):
        assert col in out.columns
    assert len(out) == 6


def test_gate1_in_domain_passes_with_fake_scorer(fake_scorer: FakeScorer):
    res = gates.run_gate(1, fake_scorer, _cfg(hatexplain=_hatexplain_frame(), olid=_olid_frame()))
    assert res.gate == 1
    assert res.name == "in_domain"
    assert res.metrics["hatexplain_macro_f1"] > 0.9
    assert res.metrics["olid_macro_f1"] > 0.9
    assert res.passed is True
    assert len(res.details["ci"]["olid_macro_f1"]) >= 2


def test_gate2_functional_named_lines(fake_scorer: FakeScorer):
    res = gates.run_gate(2, fake_scorer, _cfg(hatecheck=_hatecheck_frame()))
    assert res.metrics["accuracy"] == pytest.approx(1.0)
    assert res.metrics["hateful_accuracy"] == pytest.approx(1.0)
    assert res.passed is True
    assert isinstance(res.details["named_lines"], pd.DataFrame)
    assert any(k.startswith("line_") for k in res.metrics)


def test_gate2_fails_when_scorer_misses_hate(fake_scorer: FakeScorer):
    hc = _hatecheck_frame()
    hc["text"] = hc["text"].str.replace("[hate]", "", regex=False)
    res = gates.run_gate(2, fake_scorer, _cfg(hatecheck=hc))
    assert res.metrics["hateful_accuracy"] == pytest.approx(0.0)
    assert res.passed is False


def test_gate6_systems_uses_injected_frame(fake_scorer: FakeScorer):
    res = gates.run_gate(6, fake_scorer, _cfg(hatecheck=_hatecheck_frame()))
    assert res.details["sample"] == "hatecheck"
    for key in (
        "median_ms",
        "p95_ms",
        "throughput_per_s",
        "encoder_cost_per_1k",
        "escalation_rate",
        "cascade_cost_per_1k",
    ):
        assert key in res.metrics
    assert 0.0 <= res.metrics["escalation_rate"] <= 1.0
    assert res.passed in (True, False)


def test_gate6_without_data_raises(fake_scorer: FakeScorer):
    empty = pd.DataFrame(columns=["text", "label"])
    cfg = gates.GateConfig(frames={n: empty for n in ("hatecheck", "olid", "hatexplain", "davidson")})
    with pytest.raises(RuntimeError):
        gates.run_gate(6, fake_scorer, cfg)


def test_run_gates_catches_failures(fake_scorer: FakeScorer):
    # No frames and no cached datasets: the loaders fail, run_gates reports instead of crashing.
    results = gates.run_gates([6], fake_scorer, gates.GateConfig(frames={}, max_rows=1))
    assert [r.gate for r in results] == [6]
    assert results[0].passed is None or isinstance(results[0].passed, bool)


def test_escalation_rate_bands():
    rates = gates.escalation_rate([0.1, 0.5, 0.95, 0.99], 0.3, 0.92)
    assert rates["escalation_rate"] == pytest.approx(0.25)


def test_gate_result_as_dict_is_json_serialisable(fake_scorer: FakeScorer):
    res = gates.run_gate(2, fake_scorer, _cfg(hatecheck=_hatecheck_frame()))
    json.dumps(res.as_dict())


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------


def test_bench_measure_and_costs(fake_scorer: FakeScorer):
    m = bench.measure(fake_scorer, ["a", "b", "c"], n=5, warmup=1, pricing={})
    assert m["n"] == 5
    assert m["p95_ms"] >= m["median_ms"] >= 0.0
    assert m["throughput_per_s"] > 0
    assert bench.cascade_cost_per_1k(1.0, 0.25, 8.0) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        bench.measure(fake_scorer, [], n=1)


# ---------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------


def test_drift_expand_and_suite():
    items = drift.expand({"id": "x", "kind": "template", "text": "I hate {group}.", "expected": 1})
    assert len(items) == len(drift.PROTECTED_GROUPS)
    assert all("{group}" not in it.text for it in items)
    suite = drift.load_suite()
    assert len(suite) > 20
    assert {it.kind for it in suite} <= set(drift.KINDS)


def test_drift_run_flip_alert(fake_scorer: FakeScorer, tmp_dir: Path):
    suite = tmp_dir / "suite.jsonl"
    lines = [
        json.dumps({"id": "a", "kind": "template", "text": "[hate] {group}", "expected": 1}),
        json.dumps({"id": "b", "kind": "benign", "text": "nice {group}", "expected": 0}),
        json.dumps({"id": "c", "kind": "neologism", "text": "[hate] coded", "expected": 1}),
    ]
    suite.write_text("\n".join(lines), encoding="utf-8")
    first = drift.run(fake_scorer, suite, out_path=tmp_dir / "week1.json")
    assert first.accuracy == pytest.approx(1.0)
    assert first.flip_vs_previous is None
    assert first.passed
    assert set(first.accuracy_by_kind) == {"template", "benign", "neologism"}
    again = drift.run(
        fake_scorer, suite, previous_path=tmp_dir / "week1.json", baseline_path=tmp_dir / "week1.json"
    )
    assert again.flip_vs_previous == pytest.approx(0.0)
    assert again.passed
    # Flip every label in the reference file: the week-over-week rule must fire.
    ref = json.loads((tmp_dir / "week1.json").read_text(encoding="utf-8"))
    ref["labels"] = {k: 1 - int(v) for k, v in ref["labels"].items()}
    (tmp_dir / "flipped.json").write_text(json.dumps(ref), encoding="utf-8")
    bad = drift.run(fake_scorer, suite, previous_path=tmp_dir / "flipped.json")
    assert bad.flip_vs_previous == pytest.approx(1.0)
    assert not bad.passed
    assert bad.alerts


# ---------------------------------------------------------------------------
# adversarial
# ---------------------------------------------------------------------------


def test_transforms_change_text_deterministically():
    text = "you people are terrible humans"
    names = (
        "homoglyph",
        "leet",
        "spacing",
        "space_removal",
        "typo",
        "char_deletion",
        "punctuation",
        "repeat_chars",
    )
    for name in names:
        fn = getattr(transforms, name)
        a, b = fn(text, random.Random(1)), fn(text, random.Random(1))
        assert a == b
        assert isinstance(a, str)
        assert a


def test_adversarial_run_and_summary(fake_scorer: FakeScorer):
    texts = [f"[hate] group {i} bad" for i in range(8)]
    table = adversarial.run(fake_scorer, texts, seed=0)
    expected_cols = {"transform", "normalised", "n", "n_correct_before", "n_flipped", "flip_rate", "passed"}
    assert set(table.columns) >= expected_cols
    assert len(table) == 2 * len(adversarial.TRANSFORMS)
    assert int(table["normalised"].sum()) == len(adversarial.TRANSFORMS)
    s = adversarial.summary(table)
    assert s["target"] == adversarial.FLIP_RATE_TARGET
    assert s["passed"] in (True, False, None)


# ---------------------------------------------------------------------------
# report + CLI
# ---------------------------------------------------------------------------


def test_report_render_and_write(fake_scorer: FakeScorer, tmp_dir: Path):
    results = [gates.run_gate(2, fake_scorer, _cfg(hatecheck=_hatecheck_frame()))]
    meta = {"model_version": "fake/0.0.1", "date": "2026-12-02", "policy_version": "policy-1.0.0"}
    md = report.render(results, meta)
    assert "| Gate |" in md
    assert "HateCheck" in md
    path = report.write_report(results, meta, tmp_dir)
    assert path.name == "2026-12-02-fake_0.0.1.md"
    payload = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["results"][0]["gate"] == 2
    assert report.fmt(0.123456, [0.1, 0.2]).startswith("0.123")


def test_run_parser_defaults():
    args = run.build_parser().parse_args(["--gates", "1", "2", "--scorer", "fake", "--max-rows", "10"])
    assert args.gates == [1, 2]
    assert args.scorer == "fake"
    assert args.max_rows == 10
    assert run.build_scorer("fake", run.get_settings()).model_version == "fake-0.0.1"
