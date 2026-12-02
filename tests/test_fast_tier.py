"""Tests for the fast tier (stage 3): multi-head model, scorers, export, training smoke."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from hhd.config import Settings
from hhd.models import HEAD_SIZES, HFHateScorer, MultiHeadModel, MultiHeadScorer, get_scorer
from hhd.models.multihead import make_tiny_model_and_tokenizer
from hhd.schemas import HARASS_TYPES, HATE3_LABELS, TARGET_GROUPS, ScoreRecord


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return make_tiny_model_and_tokenizer()


def _batch(tokenizer, texts: list[str], max_length: int = 16) -> dict[str, torch.Tensor]:
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def test_head_shapes(tiny) -> None:
    model, tok = tiny
    batch = _batch(tok, ["a b c", "d e"])
    out = model(**batch)
    bsz, seq = batch["input_ids"].shape
    assert set(out) == set(HEAD_SIZES)
    assert out["hate3"].shape == (bsz, 3)
    assert out["toxic"].shape == (bsz, 1)
    assert out["harass_type"].shape == (bsz, 4)
    assert out["target"].shape == (bsz, 10)
    assert out["severity"].shape == (bsz, 4)
    assert out["rationale"].shape == (bsz, seq, 1)


def test_loss_masks_missing_heads(tiny) -> None:
    model, tok = tiny
    batch = _batch(tok, ["a b c", "d e"])
    out = model(**batch)
    bsz, seq = batch["input_ids"].shape
    labels = {
        "hate3": torch.tensor([0, 2]),
        "toxic": torch.tensor([1.0, 0.0]),
        "harass_type": torch.zeros(bsz, 4),
        "target": torch.zeros(bsz, 10),
        "severity": torch.tensor([3, 0]),
        "rationale": torch.zeros(bsz, seq),
    }
    masks = {k: torch.ones(bsz) for k in HEAD_SIZES}
    full = model.compute_loss(out, labels, masks)
    assert torch.isfinite(full) and full.item() > 0

    # Masking a head out entirely means its labels no longer matter.
    masks["severity"] = torch.zeros(bsz)
    a = model.compute_loss(out, labels, masks)
    labels["severity"] = torch.tensor([0, 3])
    b = model.compute_loss(out, labels, masks)
    assert torch.allclose(a, b)

    # Everything masked -> zero loss, still a tensor that requires grad.
    zero = model.compute_loss(out, labels, {k: torch.zeros(bsz) for k in HEAD_SIZES})
    assert zero.item() == 0.0


def test_save_and_load_roundtrip(tiny, tmp_path: Path) -> None:
    model, tok = tiny
    out_dir = tmp_path / "ckpt"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    assert (out_dir / "heads.pt").exists()
    assert (out_dir / "multihead_config.json").exists()
    loaded = MultiHeadModel.from_pretrained(out_dir)
    batch = _batch(tok, ["a b c"])
    with torch.no_grad():
        o1, o2 = model(**batch), loaded(**batch)
    for k in HEAD_SIZES:
        assert torch.allclose(o1[k], o2[k], atol=1e-6)
    assert loaded.model_version == model.model_version


def _check_record(rec: ScoreRecord, version: str) -> None:
    assert rec.model_version == version
    assert set(rec.hate3) == set(HATE3_LABELS)
    assert abs(sum(rec.hate3.values()) - 1.0) < 1e-4
    assert set(rec.harass_type) == set(HARASS_TYPES)
    assert set(rec.target) == set(TARGET_GROUPS)
    assert set(rec.severity) == {"0", "1", "2", "3"}
    assert abs(sum(rec.severity.values()) - 1.0) < 1e-4
    assert 0.0 <= rec.toxic <= 1.0
    assert rec.latency_ms is not None


def test_multihead_scorer_torch(tiny, tmp_path: Path) -> None:
    model, tok = tiny
    out_dir = tmp_path / "ckpt"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    scorer = MultiHeadScorer(model_dir=out_dir, max_length=16)
    recs = scorer.score_texts(["a b c d", "e f"])
    assert len(recs) == 2
    for r in recs:
        _check_record(r, model.model_version)
    assert recs[0].post_id == "0" and recs[1].post_id == "1"


def test_onnx_export_and_scorer(tiny, tmp_path: Path) -> None:
    from hhd.models.export_onnx import export_model

    model, tok = tiny
    out_dir = tmp_path / "ckpt"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    fp32, int8 = export_model(out_dir, tmp_path / "model.onnx", quantize=True)
    assert fp32.exists() and int8.exists()

    torch_scorer = MultiHeadScorer(model_dir=out_dir, max_length=16)
    onnx_scorer = MultiHeadScorer(onnx_path=fp32, model_dir=out_dir, max_length=16)
    int8_scorer = MultiHeadScorer(onnx_path=int8, model_dir=out_dir, max_length=16)
    texts = ["a b c d", "e f g"]
    t, o, q = torch_scorer.score_texts(texts), onnx_scorer.score_texts(texts), int8_scorer.score_texts(texts)
    for a, b in zip(t, o, strict=True):
        for k in HATE3_LABELS:
            assert abs(a.hate3[k] - b.hate3[k]) < 1e-3
        assert abs(a.toxic - b.toxic) < 1e-3
    for r in q:
        assert r.model_version.startswith(model.model_version) and "int8" in r.model_version
        _check_record(r, r.model_version)


def test_train_smoke_cli(tmp_path: Path) -> None:
    from hhd.models.train_multihead import main

    out = tmp_path / "fast-smoke"
    main(["--smoke", "--out", str(out), "--max-steps", "4", "--batch", "8", "--eval-every", "2"])
    assert (out / "heads.pt").exists()
    assert (out / "multihead_config.json").exists()
    scorer = MultiHeadScorer(model_dir=out, max_length=16)
    recs = scorer.score_texts(["a b"])
    _check_record(recs[0], scorer.model_version)


def test_get_scorer_picks_multihead_when_configured(tiny, tmp_path: Path) -> None:
    model, tok = tiny
    out_dir = tmp_path / "ckpt"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    s = get_scorer(Settings(fast_model_dir=str(out_dir)))
    assert isinstance(s, MultiHeadScorer)
    s2 = get_scorer(Settings())
    assert isinstance(s2, HFHateScorer)
    assert s2.model_version  # constructing must not download anything


def test_fake_scorer_fixture(fake_scorer) -> None:
    recs = fake_scorer.score_texts(["hello", "you [hate] [group:religion]", "[insult] you"])
    assert recs[0].risk < 0.3
    assert recs[1].hate3["hate"] > 0.9 and recs[1].top_target == "religion"
    assert recs[2].harass_type["insult"] > 0.9


@pytest.mark.skipif(not os.getenv("HHD_ONLINE_TESTS"), reason="needs model download")
def test_hf_hate_scorer_online() -> None:
    scorer = HFHateScorer()
    recs = scorer.score_texts(["I love sunny days.", "All [group] people deserve to be wiped out."], with_rationale=True)
    assert recs[0].hate3["hate"] < recs[1].hate3["hate"]
    _check_record(recs[1], scorer.model_version)
