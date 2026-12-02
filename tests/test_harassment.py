"""Harassment layer (Phase 4): thread features, the gradient-boosted model, Gate 5 evaluation, CGA loading."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import datasets, gates, harassment, own_corpus
from hhd.aggregate.aggregator import HarassmentAggregator
from hhd.aggregate.features import FEATURE_NAMES, ThreadEvent, max_window_distinct, targets, thread_features
from hhd.aggregate.model import HarassmentModel, load_model, train_model
from hhd.config import Settings
from hhd.schemas import PostRecord, SignalName
from hhd.testing import FakeScorer

T0 = datetime(2027, 4, 12, 12, 0, tzinfo=UTC)
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, harassment_model_enabled=False)


def ev(pid: str, author: str, minutes: float, parent: str | None = None, risk: float = math.nan, target: str | None = None):
    return ThreadEvent(post_id=pid, author_id=author, ts=(T0 + timedelta(minutes=minutes)).timestamp(), parent_id=parent, risk=risk, target_id=target)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------


def test_thread_features_basic_shape() -> None:
    evs = [ev("r", "op", 0, risk=0.0), ev("a", "u1", 5, "r", 0.9), ev("b", "op", 10, "a", 0.1), ev("c", "u1", 12, "b", 0.8)]
    f = thread_features(evs)
    assert set(f) == set(FEATURE_NAMES)
    assert f["n_posts"] == 4 and f["n_authors"] == 2
    assert f["max_depth"] == 3
    assert f["risk_max"] == pytest.approx(0.9)
    assert f["n_flagged"] == 2 and f["max_flagged_per_author"] == 2
    assert f["reciprocal_pairs"] == 1  # op <-> u1
    assert f["max_exchange_run"] == 4  # op, u1, op, u1
    assert targets(evs) == [None, "op", "u1", "op"]


def test_thread_features_empty_and_unscored() -> None:
    assert thread_features([])["n_posts"] == 0
    f = thread_features([ev("a", "u1", 0, target="v"), ev("b", "u2", 1, target="v")])
    assert math.isnan(f["risk_max"])
    assert f["n_flagged"] == 2  # unscored events count as flagged (runtime view)


def test_max_window_distinct_inclusive_boundary() -> None:
    day = 24 * 3600.0
    pts = [(0.0, "a"), (day, "b"), (day + 1, "c")]
    assert max_window_distinct(pts, day) == 2  # (0, a) drops out once (day + 1, c) arrives
    assert max_window_distinct([(0.0, "a"), (day, "b")], day) == 2


@pytest.mark.parametrize("n_attackers,fires", [(5, True), (4, False)])
def test_pile_on_count_matches_aggregator_replay(settings: Settings, n_attackers: int, fires: bool) -> None:
    """FR-21/FR-22: the feature count equals the aggregator's count on a replayed fixture."""
    agg = HarassmentAggregator(settings)
    evs = []
    signals = []
    for i in range(n_attackers):
        ts = T0 + timedelta(minutes=10 * i)
        evs.append(ThreadEvent(post_id=f"p{i}", author_id=f"a{i}", ts=ts.timestamp(), target_id="victim"))
        post = PostRecord(post_id=f"p{i}", platform="bluesky", author_id=f"a{i}", text="[insult]")
        signals = agg.add_flagged(post, "victim", ts)
    f = thread_features(evs)
    pile = [s for s in signals if s.signal == SignalName.pile_on]
    assert f["pile_on_authors"] == n_attackers == pile[0].count
    assert (pile[0].level == "alert") is fires
    score, alert = harassment.rule_score(evs, settings)
    assert alert == int(fires)
    assert score == pytest.approx(n_attackers / settings.pile_on_min_authors)


@pytest.mark.parametrize("days,fires", [(3, True), (2, False)])
def test_repeat_days_matches_rule(settings: Settings, days: int, fires: bool) -> None:
    evs = [ThreadEvent(post_id=f"p{d}", author_id="x", ts=(T0 + timedelta(days=d)).timestamp(), target_id="v") for d in range(days)]
    assert thread_features(evs)["repeat_days"] == days
    assert harassment.rule_score(evs, settings)[1] == int(fires)


# ---------------------------------------------------------------------------
# model and aggregator integration
# ---------------------------------------------------------------------------


def _toy_model(seed: int = 0) -> HarassmentModel:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, len(FEATURE_NAMES)))
    y = (X[:, FEATURE_NAMES.index("n_flagged_authors")] > 0).astype(int)
    return train_model(X, y, seed=seed, params={"max_iter": 20}, meta={"threshold": 0.5})


def test_model_roundtrip_and_missing_file(tmp_dir: Path) -> None:
    m = _toy_model()
    path = m.save(tmp_dir / "gbm.joblib")
    loaded = load_model(path)
    assert loaded is not None and loaded.feature_names == FEATURE_NAMES
    X = np.zeros((3, len(FEATURE_NAMES)))
    assert np.allclose(loaded.predict_proba(X), m.predict_proba(X))
    assert load_model(tmp_dir / "missing.joblib") is None
    (tmp_dir / "bad.joblib").write_bytes(b"not a model")
    assert load_model(tmp_dir / "bad.joblib") is None


def test_train_model_tolerates_all_missing_column() -> None:
    X = np.random.default_rng(0).normal(size=(50, len(FEATURE_NAMES)))
    X[:, 0] = np.nan
    y = np.arange(50) % 2
    m = train_model(X, y, params={"max_iter": 5})
    assert m.predict_proba(X).shape == (50,)


class _ConstModel:
    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        X = np.asarray(X)
        return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


def test_aggregator_falls_back_to_rules_without_model(tmp_dir: Path) -> None:
    s = Settings(_env_file=None, harassment_model_enabled=True, harassment_model_path=str(tmp_dir / "none.joblib"))
    agg = HarassmentAggregator(s)
    assert agg.model is None
    post = PostRecord(post_id="p1", platform="bluesky", author_id="a1", text="[insult]")
    assert agg.add_flagged(post, "victim", T0) == []
    assert agg.model_score("victim", T0) is None


def test_aggregator_model_adds_watch_only(settings: Settings) -> None:
    high = HarassmentModel(estimator=_ConstModel(0.9), meta={"threshold": 0.5})
    agg = HarassmentAggregator(settings, model=high)
    for i in range(2):  # below the rule's watch level (3 authors)
        post = PostRecord(post_id=f"p{i}", platform="bluesky", author_id=f"a{i}", text="[insult]")
        sigs = agg.add_flagged(post, "victim", T0 + timedelta(minutes=i))
    assert len(sigs) == 1 and sigs[0].level == "watch" and sigs[0].signal == SignalName.pile_on
    assert agg.model_score("victim", T0 + timedelta(minutes=1)) == pytest.approx(0.9)
    low = HarassmentAggregator(settings, model=HarassmentModel(estimator=_ConstModel(0.1), meta={"threshold": 0.5}))
    post = PostRecord(post_id="q", platform="bluesky", author_id="a", text="[insult]")
    assert low.add_flagged(post, "victim", T0) == []
    # The model never raises an alert: five attackers still give exactly the rule's alert.
    agg2 = HarassmentAggregator(settings, model=high)
    for i in range(5):
        post = PostRecord(post_id=f"z{i}", platform="bluesky", author_id=f"b{i}", text="[insult]")
        sigs = agg2.add_flagged(post, "victim", T0 + timedelta(minutes=i))
    assert [s.level for s in sigs if s.signal == SignalName.pile_on] == ["alert"]


# ---------------------------------------------------------------------------
# weighted metrics
# ---------------------------------------------------------------------------


def test_prevalence_weights_hit_target() -> None:
    y = np.array([1] * 50 + [0] * 50)
    for target in (0.05, 0.01, 0.3):
        w = harassment.prevalence_weights(y, target)
        assert (w[y == 1] * 1).sum() / w.sum() == pytest.approx(target)
    assert np.all(harassment.prevalence_weights(y, None) == 1)
    with pytest.raises(ValueError):
        harassment.prevalence_weights(y, 1.5)


def test_pr_auc_drops_with_prevalence_and_ci_brackets() -> None:
    rng = np.random.default_rng(0)
    y = np.array([1] * 200 + [0] * 200)
    s = np.concatenate([rng.normal(1, 1, 200), rng.normal(0, 1, 200)])
    balanced = harassment.weighted_pr_auc(y, s)
    w = harassment.prevalence_weights(y, 0.05)
    rare = harassment.weighted_pr_auc(y, s, w)
    assert rare < balanced
    lo, hi = harassment.stratified_bootstrap_ci(harassment.weighted_pr_auc, y, s, w, n=200)
    assert lo <= rare <= hi
    t = harassment.best_threshold(y, s, w)
    assert harassment.weighted_f1(y, (s >= t).astype(int), w) >= harassment.weighted_f1(y, (s >= 0).astype(int), w)


def test_beats_per_post_rule() -> None:
    table = pd.DataFrame(
        [
            {"dataset": "d", "prevalence": "0.05", "system": "per_post", "pr_lo": 0.05, "pr_hi": 0.10},
            {"dataset": "d", "prevalence": "0.05", "system": "gbm", "pr_lo": 0.12, "pr_hi": 0.2},
            {"dataset": "d", "prevalence": "0.05", "system": "rules", "pr_lo": 0.08, "pr_hi": 0.2},
        ]
    )
    assert harassment.beats_per_post(table, "d", "0.05", "gbm") is True
    assert harassment.beats_per_post(table, "d", "0.05", "rules") is False
    assert harassment.beats_per_post(table, "d", "0.01", "gbm") is None


# ---------------------------------------------------------------------------
# CGA-CMV and own corpus evaluation (synthetic, no network)
# ---------------------------------------------------------------------------


def test_cga_frame_and_sampling() -> None:
    df = datasets.cga_frame(own_corpus.make_synthetic_cga({"train": 10, "val": 4, "test": 4}))
    assert df.groupby("conversation_id")["is_last"].sum().eq(1).all()
    assert set(df["label"]) == {0, 1}
    small = datasets.sample_conversations(df, 12)
    assert small["conversation_id"].nunique() <= 12
    assert set(small["split"]) == {"train", "val", "test"}


def test_load_cga_cmv_from_parquet(tmp_dir: Path) -> None:
    raw = own_corpus.make_synthetic_cga({"train": 3, "val": 2, "test": 2})
    for split, g in raw.groupby("split"):
        g.to_parquet(tmp_dir / f"{split}.parquet", index=False)
    df = datasets.load_cga_cmv(data_dir=tmp_dir)
    assert df["conversation_id"].nunique() == 14
    with pytest.raises(FileNotFoundError):
        datasets.load_cga_cmv(data_dir=tmp_dir / "nope")


def test_run_cga_on_synthetic(settings: Settings, tmp_dir: Path) -> None:
    utts = datasets.cga_frame(own_corpus.make_synthetic_cga())
    res = harassment.run_cga(FakeScorer(), settings, utts=utts, n_bootstrap=50, cache_dir=tmp_dir)
    assert set(res.table["system"]) == {"per_post", "rules", "gbm", "gbm_flagged_view"}
    assert set(res.table["prevalence"]) == {"as sampled", "0.05", "0.01"}
    gbm = harassment.lookup(res.table, "cga_cmv", "as sampled", "gbm")
    assert gbm is not None and gbm["pr_auc"] > 0.6  # markers in the prefix make it learnable
    assert res.n_conversations == {"train": 120, "val": 50, "test": 50}
    assert 0 < res.model.meta["threshold"] < 1
    # the score cache is reused on a second run
    cache = list(tmp_dir.glob("*.parquet"))
    assert len(cache) == 1 and len(pd.read_parquet(cache[0])) == (~utts["is_last"]).sum()


def test_run_own_corpus_synthetic(settings: Settings) -> None:
    posts = own_corpus.make_synthetic_corpus(n_threads=120, seed=1)
    assert own_corpus.validate(posts) == []
    table = harassment.run_own_corpus(FakeScorer(), settings, posts, n_bootstrap=50, n_folds=3)
    assert {"own_corpus", "own_corpus_reweighted"} <= set(table["dataset"])
    rules = harassment.lookup(table, "own_corpus", "as sampled", "rules")
    per_post = harassment.lookup(table, "own_corpus", "as sampled", "per_post")
    assert rules is not None and per_post is not None and rules["pr_auc"] > per_post["pr_auc"]


def test_gate5_with_injected_frames() -> None:
    cfg = gates.GateConfig(
        n_bootstrap=30,
        frames={"cga_cmv": datasets.cga_frame(own_corpus.make_synthetic_cga({"train": 40, "val": 15, "test": 15}))},
    )
    res = gates.gate5_harassment(FakeScorer(), cfg)
    assert "cga_cmv_gbm_p005_pr_auc" in res.metrics
    assert "own_synthetic_thread_gbm_pr_auc" in res.metrics
    assert "harassment_table" in res.details
    assert res.passed in (True, False)  # decided by CGA only; the synthetic stand-in never decides
    assert "synthetic" in res.details["note"]


def test_gate5_post_level_only_own_corpus() -> None:
    frame = pd.DataFrame({"text": ["[insult] x", "fine", "[hate] y", "ok"], "label": [1, 0, 1, 0]})
    res = gates.gate5_harassment(FakeScorer(), gates.GateConfig(n_bootstrap=10, frames={"own_corpus": frame}))
    assert res.metrics["own_corpus_positive_f1"] == pytest.approx(1.0)
    assert "own_corpus_thread_note" in res.details
    assert res.passed is None


# ---------------------------------------------------------------------------
# download script: ConvoKit zip parsing
# ---------------------------------------------------------------------------


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_convokit_zip(tmp_dir: Path) -> None:
    dl = _load_script("download_datasets")
    assert dl.CATALOGUE["cga_cmv"].kind == "convokit_zip"
    convs = {
        "c1": {"meta": {"pair_id": "c2", "has_removed_comment": True, "split": "train"}, "vectors": []},
        "c2": {"meta": {"pair_id": "c1", "has_removed_comment": False, "split": "test"}, "vectors": []},
    }
    utts = [
        {"id": "u1", "conversation_id": "c1", "text": "hi", "speaker": "a", "reply-to": None, "timestamp": 1, "meta": {"score": 3, "parsed": [1]}},
        {"id": "u2", "conversation_id": "c1", "text": "yo", "speaker": "b", "reply-to": "u1", "timestamp": 2, "meta": {}},
        {"id": "u3", "conversation_id": "c2", "text": "x", "speaker": "c", "reply-to": None, "timestamp": 3, "meta": {}},
    ]
    zpath = tmp_dir / "c.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("corpus/conversations.json", json.dumps(convs))
        zf.writestr("corpus/utterances.jsonl", "\n".join(json.dumps(u) for u in utts) + "\n")
        zf.writestr("__MACOSX/corpus/._conversations.json", "junk")
    out = dl.parse_convokit_zip(zpath)
    assert sorted(out) == ["test", "train"]
    assert [r["utterance_id"] for r in out["train"]] == ["u1", "u2"]
    assert out["train"][1]["reply_to"] == "u1" and out["train"][0]["has_removed_comment"] is True
    assert "parsed" not in out["train"][0]
    # With the zip already in place the downloader parses it without touching the network.
    (tmp_dir / "cga").mkdir()
    (tmp_dir / "cga" / "cga_cmv.zip").write_bytes(zpath.read_bytes())
    rows = dl._download_convokit(dl.CATALOGUE["cga_cmv"], tmp_dir / "cga", None)
    assert rows == {"test": 1, "train": 2}
    assert (tmp_dir / "cga" / "train.parquet").exists()
