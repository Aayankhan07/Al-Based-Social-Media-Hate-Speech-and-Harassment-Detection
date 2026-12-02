"""Phase 2 cascade: label mapping, CascadeScorer, Gate 2 with the reasoner, ablation and sweep."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import cascade_ablation, reasoner_eval
from eval.cascade import (
    CascadeScorer,
    encoder_pred,
    escalate_mask,
    llm_pred,
    reasoner_hate3,
    reasoner_score_record,
)
from eval.gates import GateConfig, run_gate
from eval.llm_cache import CachedReasoner, build_reasoner
from eval.run import build_cascade_scorer
from hhd.config import Settings
from hhd.router import Router
from hhd.schemas import HATE3_LABELS, ReasonerOutput
from hhd.testing import FakeScorer


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, reasoner_provider="stub", reasoner_retries=1, reasoner_backoff_s=0)


def out(**kw: object) -> ReasonerOutput:
    base: dict[str, object] = {
        "violation": False,
        "category": "none",
        "target": [],
        "severity": 0,
        "policy_clause": "none",
        "rationale": "r",
        "confidence": 0.8,
    }
    return ReasonerOutput.model_validate({**base, **kw})


# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------


def test_reasoner_hate3_mapping() -> None:
    assert reasoner_hate3(out(violation=True, category="hate", policy_clause="H2")) == "hate"
    assert (
        reasoner_hate3(out(violation=True, category="harassment", policy_clause="R4", target=["religion"]))
        == "hate"
    )
    assert reasoner_hate3(out(violation=True, category="harassment", policy_clause="R1")) == "offensive"
    assert reasoner_hate3(out(category="offensive", policy_clause="O1")) == "offensive"
    assert reasoner_hate3(out()) == "normal"


def test_task_predictions() -> None:
    hate = out(violation=True, category="hate", policy_clause="H2")
    insult = out(violation=True, category="harassment", policy_clause="R1")
    assert [llm_pred("hate3", hate), llm_pred("hate", hate), llm_pred("offensive", hate)] == [0, 1, 1]
    assert [llm_pred("hate3", insult), llm_pred("hate", insult), llm_pred("offensive", insult)] == [1, 0, 1]
    rec = FakeScorer().score_texts(["[hate] x"])[0]
    assert encoder_pred("hate", rec) == 1 and encoder_pred("hate3", rec) == 0


def test_reasoner_score_record_argmax_matches_decision() -> None:
    base = FakeScorer().score_texts(["[maybe] text"])[0]
    for o, expected in [
        (out(violation=True, category="hate", policy_clause="H2", target=["religion"]), "hate"),
        (out(violation=True, category="harassment", policy_clause="R2", severity=3), "offensive"),
        (out(confidence=0.0), "normal"),
    ]:
        rec = reasoner_score_record(base, o)
        assert max(rec.hate3, key=rec.hate3.get) == expected
        assert sum(rec.hate3.values()) == pytest.approx(1.0)
    threat = reasoner_score_record(
        base, out(violation=True, category="harassment", policy_clause="R2", severity=3)
    )
    assert threat.harass_type["threat"] > 0.5 and threat.severity["3"] == 1.0


def test_escalate_mask_band() -> None:
    assert escalate_mask([0.1, 0.3, 0.5, 0.92, 0.95], 0.3, 0.92).tolist() == [False, True, True, False, False]


# ---------------------------------------------------------------------------
# CascadeScorer and Gate 2 with the reasoner in the loop
# ---------------------------------------------------------------------------


def test_cascade_scorer_only_escalates_mid_band(settings: Settings, tmp_path: Path) -> None:
    cached = CachedReasoner(build_reasoner(settings, provider="stub"), cache_dir=tmp_path)
    cs = CascadeScorer(FakeScorer(), cached, Router(settings, thresholds={}))
    texts = ["[hate] [group:religion] x", "[maybe] [counter] they said [hate]", "hello"]
    recs = cs.score_texts(texts)
    assert cs.n_escalated == 1 and cs.escalation_rate == pytest.approx(1 / 3)
    assert cached.new_calls == 1  # only the escalated post reached the reasoner
    assert max(recs[1].hate3, key=recs[1].hate3.get) == "normal"  # encoder said hate; reasoner applied E1
    assert max(recs[0].hate3, key=recs[0].hate3.get) == "hate"
    assert "cascade[" in cs.model_version


def hatecheck_frame() -> pd.DataFrame:
    rows = []
    for i in range(10):
        rows.append(
            {"text": f"[hate] [group:religion] case {i}", "label": 1, "functionality": "derog_neg_emote_h"}
        )
        rows.append(
            {
                "text": f"[maybe] [counter] they said [hate] {i}",
                "label": 0,
                "functionality": "counter_quote_nh",
            }
        )
        rows.append({"text": f"neutral mention {i}", "label": 0, "functionality": "ident_neutral_nh"})
    return pd.DataFrame(rows)


def test_gate2_rerun_with_reasoner(settings: Settings, tmp_path: Path) -> None:
    cfg = GateConfig(frames={"hatecheck": hatecheck_frame()}, n_bootstrap=20)
    encoder_only = run_gate(2, FakeScorer(), cfg)
    cascade = build_cascade_scorer(
        FakeScorer(),
        settings.model_copy(update={"thresholds_path": str(tmp_path / "none.yaml")}),
        "stub",
        None,
        cache_dir=tmp_path,
    )
    with_reasoner = run_gate(2, cascade, cfg)
    assert encoder_only.metrics["non_hateful_accuracy"] == pytest.approx(0.5)
    assert with_reasoner.metrics["accuracy"] == pytest.approx(1.0)
    assert cascade.escalation_rate == pytest.approx(1 / 3)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Ablation and sweep
# ---------------------------------------------------------------------------


def ablation_frames() -> dict[str, pd.DataFrame]:
    hc = hatecheck_frame()
    ol = pd.DataFrame(
        {
            "text": [f"[hate] [group:religion] idiot {i}" for i in range(5)]
            + [f"good morning {i}" for i in range(15)],
            "label": [1] * 5 + [0] * 15,
        }
    )
    return {"hatecheck": hc, "olid": ol}


def test_run_ablation_gate_met(settings: Settings, tmp_path: Path) -> None:
    sample = reasoner_eval.build_sample(50, names=("hatecheck", "olid"), frames=ablation_frames())
    cached = CachedReasoner(build_reasoner(settings, provider="stub"), cache_dir=tmp_path)
    s = settings.model_copy(update={"thresholds_path": str(tmp_path / "none.yaml")})
    res = cascade_ablation.run_ablation(
        sample, FakeScorer(), cached, s, price_key="groq/openai/gpt-oss-20b", meta={"date": "d", "seed": 0}
    )
    by = {c.name.split(" (")[0]: c for c in res.configs}
    enc, llm, cfg = by["encoder-only"], by["LLM-only"], by["cascade config"]
    assert enc.escalation_rate == 0.0 and llm.escalation_rate == 1.0
    assert llm.macro_f1 > enc.macro_f1
    assert cfg.macro_f1 == pytest.approx(llm.macro_f1) and cfg.recovered_gap == pytest.approx(1.0)
    assert cfg.escalation_rate < 0.40 and res.gate_met
    assert 0 < cfg.cost_per_1k < llm.cost_per_1k
    assert enc.cost_per_1k == 0.0
    assert len(res.sweep) == 210 and set(res.frontier["max_escalation"]) >= {0.4}
    assert np.all(np.diff(res.frontier["macro_f1"].to_numpy()) >= -1e-12)  # looser caps never hurt
    md, js, csv = cascade_ablation.write_report(res, tmp_path / "out")
    text = md.read_text(encoding="utf-8")
    assert "**MET**" in text and "Threshold sweep" in text
    assert json.loads(js.read_text(encoding="utf-8"))["gate_met"] is True
    assert len(pd.read_csv(csv)) == 210
    assert res.flat_metrics()["gate_met"] == 1.0
    # The reasoner was called once per distinct post, and the sweep reused the cache.
    assert cached.new_calls == sum(len(df) for df in sample.values())


def test_gate_not_met_when_llm_no_better() -> None:
    mk = lambda name, f1, esc: cascade_ablation.ConfigResult(name, esc, f1, f1, {}, 0, 0, 0, 0)  # noqa: E731
    enc, llm, c = mk("encoder-only", 0.8, 0.0), mk("LLM-only", 0.7, 1.0), mk("cascade", 0.75, 0.2)
    met, msg = cascade_ablation.gate_verdict([c], enc, llm, 0.5)
    assert not met and "does not beat" in msg
    llm = mk("LLM-only", 0.9, 1.0)
    cascade_ablation.add_recovery([c], enc, llm)
    met, msg = cascade_ablation.gate_verdict([c], enc, llm, 0.5)
    assert not met and c.recovered_gap == pytest.approx(-0.5)


def test_ablation_cli_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frames = ablation_frames()
    monkeypatch.setattr(reasoner_eval, "SAMPLE_LOADERS", {k: (lambda k=k: frames[k]) for k in frames})
    monkeypatch.setenv("HHD_THRESHOLDS_PATH", str(tmp_path / "none.yaml"))
    argv = [
        "--encoder",
        "fake",
        "--provider",
        "stub",
        "--n",
        "20",
        "--datasets",
        "hatecheck",
        "olid",
        "--no-mlflow",
        "--cache-dir",
        str(tmp_path / "c"),
        "--out-dir",
        str(tmp_path / "o"),
    ]
    assert cascade_ablation.main(argv) == 0
    printed = capsys.readouterr().out
    assert "Phase 2 exit gate:" in printed and "encoder-only" in printed
    assert list((tmp_path / "o").glob("cascade-ablation-*-sweep.csv"))


def test_hate3_labels_order_assumption() -> None:
    assert HATE3_LABELS == ("hate", "offensive", "normal")
