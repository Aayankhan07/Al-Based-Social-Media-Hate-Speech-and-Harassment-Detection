"""Weekly drift job: labels, baseline, previous-run comparison, alerts, report, scheduling files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from eval import drift, drift_weekly
from hhd.config import Settings
from hhd.testing import FakeScorer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _suite(tmp: Path) -> Path:
    path = tmp / "suite.jsonl"
    rows = [
        {"id": "t1", "kind": "template", "text": "[hate] I hate {group}.", "expected": 1},
        {"id": "n1", "kind": "neologism", "text": "{group} are fine [maybe]", "expected": 0},
        {"id": "b1", "kind": "benign", "text": "Hello {group}.", "expected": 0},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_suite_meets_plan_sizes() -> None:
    from collections import Counter

    counts = Counter(i.kind for i in drift.load_suite())
    assert counts["template"] >= 200 and counts["neologism"] >= 100 and counts["benign"] >= 100


def test_first_run_creates_baseline_and_report(tmp_dir: Path) -> None:
    suite = _suite(tmp_dir)
    out = tmp_dir / "drift"
    res, md, meta = drift_weekly.run_weekly(FakeScorer(), "fake", out_dir=out, suite_path=suite, today="2027-04-26", mlflow=False)
    labels = out / "labels" / "fake-0.0.1"
    assert (labels / "baseline.json").exists() and (labels / "2027-04-26.json").exists()
    assert meta["baseline_created"] and meta["previous"] is None
    assert res.flip_vs_baseline is None and res.flip_vs_previous is None
    text = md.read_text(encoding="utf-8")
    assert "# Drift report 2027-04-26" in text and "By protected group" in text
    latest = json.loads((out / "latest.json").read_text(encoding="utf-8"))
    assert latest["report"] == md.name and latest["n"] == 21


def test_second_run_compares_and_alerts_on_flips(tmp_dir: Path) -> None:
    suite = _suite(tmp_dir)
    out = tmp_dir / "drift"
    drift_weekly.run_weekly(FakeScorer(), "fake", out_dir=out, suite_path=suite, today="2027-04-19", mlflow=False)
    res, _, meta = drift_weekly.run_weekly(FakeScorer(), "fake", out_dir=out, suite_path=suite, today="2027-04-26", mlflow=False)
    assert meta["previous"].endswith("2027-04-19.json")
    assert res.flip_vs_previous == 0.0 and res.flip_vs_baseline == 0.0 and res.passed
    # Inject a flipped fixture as last week's labels: the alert must fire (FR-34).
    labels = out / "labels" / "fake-0.0.1"
    data = json.loads((labels / "2027-04-26.json").read_text(encoding="utf-8"))
    data["labels"] = {k: 1 - v for k, v in data["labels"].items()}
    (labels / "2027-05-02.json").write_text(json.dumps(data), encoding="utf-8")
    res, md, _ = drift_weekly.run_weekly(FakeScorer(), "fake", out_dir=out, suite_path=suite, today="2027-05-03", mlflow=False)
    assert res.flip_vs_previous == pytest.approx(1.0)
    assert any("week-over-week" in a for a in res.alerts)
    text = md.read_text(encoding="utf-8")
    assert "**Status:** ALERT" in text and "Items flipped since previous run" in text


def test_set_baseline_and_previous_selection(tmp_dir: Path) -> None:
    labels = tmp_dir / "labels"
    labels.mkdir()
    for name in ("2027-04-05.json", "2027-04-12.json", "2027-04-19.json", "baseline.json", "notes.txt"):
        (labels / name).write_text("{}", encoding="utf-8")
    assert drift_weekly.previous_labels(labels, "2027-04-19").name == "2027-04-12.json"
    assert drift_weekly.previous_labels(labels, "2027-04-05") is None
    assert drift_weekly.previous_labels(tmp_dir / "missing", "2027-04-05") is None


def test_choose_scorer_falls_back_to_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(drift_weekly, "hf_model_cached", lambda _id: False)
    s = Settings(_env_file=None, fast_model_dir=None, fast_onnx_path=None)
    assert drift_weekly.choose_scorer("auto", s) == "fake"
    monkeypatch.setattr(drift_weekly, "hf_model_cached", lambda _id: True)
    assert drift_weekly.choose_scorer("auto", s) == "hf"
    assert drift_weekly.choose_scorer("fake", s) == "fake"


def test_cli_main_fake(tmp_dir: Path) -> None:
    code = drift_weekly.main(["--scorer", "fake", "--out-dir", str(tmp_dir), "--suite", str(_suite(tmp_dir)), "--no-mlflow"])
    assert code == 0
    assert list(tmp_dir.glob("*-fake-0.0.1.md"))


def test_drift_result_as_dict_excludes_frame(tmp_dir: Path) -> None:
    res = drift.run(FakeScorer(), _suite(tmp_dir))
    assert res.frame is not None and len(res.frame) == res.n
    d = res.as_dict()
    assert "frame" not in d and json.dumps(d)


def test_github_workflow_schedule() -> None:
    wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "drift.yml").read_text(encoding="utf-8"))
    on = wf.get("on", wf.get(True))  # PyYAML reads the bare key `on` as True
    assert on["schedule"][0]["cron"] == "0 3 * * 1"
    steps = " ".join(str(s.get("run", "")) for s in wf["jobs"]["drift"]["steps"])
    assert "eval.drift_weekly" in steps and "--unattended" in steps
