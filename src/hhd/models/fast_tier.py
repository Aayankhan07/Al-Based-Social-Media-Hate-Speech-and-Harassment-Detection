"""Stage 3: fast-tier scorers implementing the ``Scorer`` protocol.

* ``HFHateScorer`` wraps the off-the-shelf binary ``cardiffnlp/twitter-roberta-base-hate-latest``
  checkpoint and maps it onto the full ``ScoreRecord`` heuristically.
* ``MultiHeadScorer`` runs a fine-tuned ``MultiHeadModel`` from a checkpoint directory
  (PyTorch) or an exported ONNX file (fp32 or INT8).
* ``get_scorer(settings)`` picks between them.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase

from hhd.config import Settings
from hhd.models.multihead import HEAD_ORDER, HEAD_SIZES, MultiHeadModel, read_multihead_config
from hhd.schemas import HARASS_TYPES, HATE3_LABELS, SEVERITY_LEVELS, TARGET_GROUPS, RationaleSpan, ScoreRecord

DEFAULT_HF_MODEL = "cardiffnlp/twitter-roberta-base-hate-latest"
_RATIONALE_MAX_TOKENS = 8
_RATIONALE_MIN_DELTA = 0.05


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _severity_from_prob(p: float) -> int:
    return 2 if p > 0.9 else 1 if p > 0.5 else 0


def _one_hot_severity(level: int, confidence: float = 0.9) -> dict[str, float]:
    rest = (1.0 - confidence) / (len(SEVERITY_LEVELS) - 1)
    return {str(i): (confidence if i == level else rest) for i in SEVERITY_LEVELS}


def _merge_token_spans(
    offsets: Sequence[tuple[int, int]], scores: Sequence[float], threshold: float
) -> list[RationaleSpan]:
    """Turn per-token scores into character spans, merging adjacent selected tokens."""
    spans: list[RationaleSpan] = []
    for (start, end), s in zip(offsets, scores, strict=True):
        if end <= start or s < threshold:
            continue
        if spans and start <= spans[-1].end + 1:
            spans[-1] = RationaleSpan(start=spans[-1].start, end=end, score=max(spans[-1].score, float(s)))
        else:
            spans.append(RationaleSpan(start=start, end=end, score=float(s)))
    return spans


# --------------------------------------------------------------------------
# Off-the-shelf binary hate model
# --------------------------------------------------------------------------


class HFHateScorer:
    """Binary HATE / NOT-HATE classifier mapped onto the six-head ``ScoreRecord``."""

    def __init__(
        self,
        model_id: str = DEFAULT_HF_MODEL,
        *,
        max_length: int = 128,
        device: str = "cpu",
        batch_size: int = 32,
        model_version: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size
        self.model_version = model_version or f"hf:{model_id.split('/')[-1]}"
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._model: Any = None
        self._hate_index: int | None = None

    # Loading is lazy so constructing the scorer never touches the network.
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        self._model.to(self.device)
        self._model.eval()
        id2label = {int(k): str(v).upper() for k, v in self._model.config.id2label.items()}
        hate_ids = [i for i, lab in id2label.items() if lab == "HATE" or lab.startswith("HATE")]
        if not hate_ids:
            hate_ids = [i for i, lab in id2label.items() if "HATE" in lab and "NOT" not in lab]
        self._hate_index = hate_ids[0] if hate_ids else max(id2label)

    @torch.no_grad()
    def _hate_probs(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._hate_index is not None
        probs: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            enc = self._tokenizer(
                chunk, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            logits = self._model(**enc).logits.float().cpu().numpy()
            probs.append(_softmax(logits)[:, self._hate_index])
        return np.concatenate(probs) if probs else np.zeros(0)

    def _rationale(self, text: str, p_full: float) -> list[RationaleSpan]:
        """Leave-one-out saliency on at most the top-k longest word tokens."""
        assert self._tokenizer is not None
        enc = self._tokenizer(text, truncation=True, max_length=self.max_length, return_offsets_mapping=True)
        offsets = [(s, e) for (s, e) in enc["offset_mapping"] if e > s]
        words = [(s, e) for (s, e) in offsets if any(ch.isalpha() for ch in text[s:e])]
        candidates = sorted(words, key=lambda se: se[1] - se[0], reverse=True)[:_RATIONALE_MAX_TOKENS]
        if not candidates:
            return []
        ablated = [text[:s] + text[e:] for s, e in candidates]
        deltas = p_full - self._hate_probs(ablated)
        kept = sorted(
            ((s, e, float(d)) for (s, e), d in zip(candidates, deltas, strict=True) if d >= _RATIONALE_MIN_DELTA),
            key=lambda t: t[0],
        )
        return _merge_token_spans([(s, e) for s, e, _ in kept], [d for _, _, d in kept], threshold=0.0)

    def score_texts(self, texts: list[str], *, with_rationale: bool = False) -> list[ScoreRecord]:
        t0 = time.perf_counter()
        probs = self._hate_probs(list(texts))
        per_item_ms = (time.perf_counter() - t0) * 1000.0 / max(len(texts), 1)
        records: list[ScoreRecord] = []
        for i, (text, p) in enumerate(zip(texts, probs, strict=True)):
            p = float(np.clip(p, 0.0, 1.0))
            spans = self._rationale(text, p) if with_rationale and p > 0.5 else []
            records.append(
                ScoreRecord(
                    post_id=str(i),
                    model_version=self.model_version,
                    hate3={"hate": p, "offensive": 0.0, "normal": 1.0 - p},
                    toxic=p,
                    harass_type={k: (p if k == "identity_attack" else 0.0) for k in HARASS_TYPES},
                    target={k: (p if k == "other" else (1.0 - p if k == "none" else 0.0)) for k in TARGET_GROUPS},
                    severity=_one_hot_severity(_severity_from_prob(p)),
                    rationale=spans,
                    latency_ms=per_item_ms,
                )
            )
        return records


# --------------------------------------------------------------------------
# Fine-tuned multi-head model (torch checkpoint or ONNX)
# --------------------------------------------------------------------------


class MultiHeadScorer:
    """Runs a ``MultiHeadModel`` and returns full ``ScoreRecord`` objects."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        onnx_path: str | Path | None = None,
        tokenizer_dir: str | Path | None = None,
        max_length: int = 128,
        device: str = "cpu",
        batch_size: int = 32,
        rationale_threshold: float = 0.5,
        model_version: str | None = None,
    ) -> None:
        if model_dir is None and onnx_path is None:
            raise ValueError("MultiHeadScorer needs model_dir and/or onnx_path")
        self.model_dir = Path(model_dir) if model_dir else None
        self.onnx_path = Path(onnx_path) if onnx_path else None
        cfg_dir: Path = self.model_dir if self.model_dir is not None else self.onnx_path.parent  # type: ignore[union-attr]
        tok_dir = Path(tokenizer_dir) if tokenizer_dir else cfg_dir
        self.tokenizer = AutoTokenizer.from_pretrained(tok_dir)
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size
        self.rationale_threshold = rationale_threshold

        try:
            cfg = read_multihead_config(cfg_dir)
        except FileNotFoundError:
            cfg = {}
        self.model_version = model_version or str(cfg.get("model_version", "fast-0.1.0"))
        if self.onnx_path is not None and model_version is None:
            self.model_version = f"{self.model_version}+{self.onnx_path.stem}"

        self._model: MultiHeadModel | None = None
        self._session: Any = None
        self._onnx_outputs: list[str] = []
        if self.onnx_path is not None:
            import onnxruntime as ort

            self._session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
            self._onnx_outputs = [o.name for o in self._session.get_outputs()]
        else:
            assert self.model_dir is not None
            self._model = MultiHeadModel.from_pretrained(self.model_dir, device=device)

    @property
    def backend(self) -> str:
        return "onnx" if self._session is not None else "torch"

    def _run(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> dict[str, np.ndarray]:
        if self._session is not None:
            feeds = {"input_ids": input_ids.astype(np.int64), "attention_mask": attention_mask.astype(np.int64)}
            outs = self._session.run(None, feeds)
            return dict(zip(self._onnx_outputs, outs, strict=True))
        assert self._model is not None
        with torch.no_grad():
            out = self._model(
                torch.as_tensor(input_ids, device=self.device), torch.as_tensor(attention_mask, device=self.device)
            )
        return {k: v.float().cpu().numpy() for k, v in out.items()}

    def score_texts(self, texts: list[str]) -> list[ScoreRecord]:
        records: list[ScoreRecord] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start : start + self.batch_size])
            t0 = time.perf_counter()
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
                return_offsets_mapping=True,
            )
            logits = self._run(enc["input_ids"], enc["attention_mask"])
            per_item_ms = (time.perf_counter() - t0) * 1000.0 / max(len(chunk), 1)
            hate3 = _softmax(logits["hate3"])
            toxic = _sigmoid(logits["toxic"]).reshape(len(chunk))
            harass = _sigmoid(logits["harass_type"])
            target = _sigmoid(logits["target"])
            severity = _softmax(logits["severity"])
            rationale = _sigmoid(logits["rationale"]).reshape(len(chunk), -1)
            for j in range(len(chunk)):
                am = enc["attention_mask"][j]
                offsets = [(int(o[0]), int(o[1])) for o in enc["offset_mapping"][j]]
                tok_scores = [float(s) if m else 0.0 for s, m in zip(rationale[j], am, strict=True)]
                records.append(
                    ScoreRecord(
                        post_id=str(start + j),
                        model_version=self.model_version,
                        hate3=dict(zip(HATE3_LABELS, map(float, hate3[j]), strict=True)),
                        toxic=float(toxic[j]),
                        harass_type=dict(zip(HARASS_TYPES, map(float, harass[j]), strict=True)),
                        target=dict(zip(TARGET_GROUPS, map(float, target[j]), strict=True)),
                        severity={str(i): float(severity[j][i]) for i in SEVERITY_LEVELS},
                        rationale=_merge_token_spans(offsets, tok_scores, self.rationale_threshold),
                        latency_ms=per_item_ms,
                    )
                )
        return records


# --------------------------------------------------------------------------


def get_scorer(settings: Settings) -> HFHateScorer | MultiHeadScorer:
    """Pick the fine-tuned multi-head model when configured, else the public binary model."""
    if settings.fast_onnx_path or settings.fast_model_dir:
        return MultiHeadScorer(
            model_dir=settings.fast_model_dir,
            onnx_path=settings.fast_onnx_path,
            max_length=settings.fast_max_length,
            device=settings.fast_device,
        )
    return HFHateScorer(settings.fast_model_id, max_length=settings.fast_max_length, device=settings.fast_device)


__all__ = ["HFHateScorer", "MultiHeadScorer", "get_scorer", "HEAD_ORDER", "HEAD_SIZES"]
