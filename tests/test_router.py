"""Tests for the confidence router (stage 4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from hhd.config import Settings
from hhd.router import Router, load_thresholds
from hhd.schemas import HARASS_TYPES, TARGET_GROUPS, ScoreRecord


def _score(hate: float, *, target: str = "none", harass: float = 0.0, toxic: float | None = None) -> ScoreRecord:
    return ScoreRecord(
        post_id="p",
        model_version="fake",
        hate3={"hate": hate, "offensive": 0.0, "normal": 1.0 - hate},
        toxic=hate if toxic is None else toxic,
        harass_type={k: (harass if k == "insult" else 0.0) for k in HARASS_TYPES},
        target={k: (0.9 if k == target else 0.01) for k in TARGET_GROUPS},
    )


@pytest.fixture
def router() -> Router:
    return Router(Settings(), {"default": {"low": 0.30, "high": 0.92, "strict": 0.97}})


def test_pass_band(router: Router) -> None:
    d = router.route(_score(0.1))
    assert d.band == "pass"
    assert d.score == pytest.approx(0.1)
    assert d.threshold_low == 0.30 and d.threshold_high == 0.92
    assert "default" in d.reason and "low" in d.reason


def test_escalate_band(router: Router) -> None:
    d = router.route(_score(0.6))
    assert d.band == "escalate"
    assert "default" in d.reason


def test_auto_label_band(router: Router) -> None:
    d = router.route(_score(0.95))
    assert d.band == "auto_label"
    assert "high" in d.reason


def test_boundaries_are_inclusive_on_high_and_exclusive_on_low(router: Router) -> None:
    assert router.route(_score(0.30)).band == "escalate"
    assert router.route(_score(0.92)).band == "auto_label"
    assert router.route(_score(0.2999)).band == "pass"


def test_uses_score_risk_not_hate_alone(router: Router) -> None:
    d = router.route(_score(0.05, harass=0.95))
    assert d.band == "auto_label"
    assert d.score == pytest.approx(0.95)


def test_per_target_override() -> None:
    thresholds = {"default": {"low": 0.30, "high": 0.92, "strict": 0.97}, "religion": {"low": 0.20, "high": 0.80}}
    r = Router(Settings(), thresholds)
    d = r.route(_score(0.85, target="religion"))
    assert d.band == "auto_label"
    assert d.target_group == "religion"
    assert d.threshold_high == 0.80
    assert "religion" in d.reason
    # same score on a group without override uses the default row
    assert r.route(_score(0.85, target="gender")).band == "escalate"
    # partial override falls back to default for missing keys
    assert r.route(_score(0.25, target="religion")).band == "escalate"


def test_strict_threshold_exposed(router: Router) -> None:
    assert router.strict_threshold("none") == 0.97
    assert router.strict_met(_score(0.98)) is True
    assert router.strict_met(_score(0.95)) is False


def test_loads_from_settings_yaml(tmp_path: Path) -> None:
    yaml_path = tmp_path / "thresholds.yaml"
    yaml_path.write_text("default:\n  low: 0.4\n  high: 0.9\n  strict: 0.99\ngender:\n  high: 0.85\n", encoding="utf-8")
    r = Router(Settings(thresholds_path=str(yaml_path)))
    assert r.route(_score(0.35)).band == "pass"
    assert r.route(_score(0.86, target="gender")).band == "auto_label"
    assert load_thresholds(yaml_path)["gender"] == {"high": 0.85}


def test_missing_yaml_falls_back_to_settings(tmp_path: Path) -> None:
    s = Settings(thresholds_path=str(tmp_path / "nope.yaml"), threshold_low=0.5, threshold_high=0.8)
    r = Router(s)
    d = r.route(_score(0.45))
    assert d.band == "pass" and d.threshold_low == 0.5 and d.threshold_high == 0.8


def test_default_repo_yaml_loads() -> None:
    r = Router(Settings())
    assert r.thresholds["default"]["low"] == 0.30
