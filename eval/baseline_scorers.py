"""Reference scorers for the Phase 0 baseline table (docs/10-roadmap.md, Phase 0 week 2).

Each one implements the ``hhd.schemas.Scorer`` protocol, so the gates score it exactly
like the fast tier:

- ``DetoxifyScorer``: Detoxify ``unbiased``. Uses the Hugging Face copy of the same
  weights (``unitary/unbiased-toxic-roberta``) through ``transformers``, so no extra
  dependency is needed. Multi-label sigmoid outputs.
- ``OmniModerationScorer``: OpenAI ``omni-moderation-latest`` (free endpoint). Needs
  ``OPENAI_API_KEY`` or ``HHD_OPENAI_API_KEY``.

Mapping onto ``ScoreRecord`` (both scorers): ``hate`` is the identity-attack / hate
probability, ``offensive`` the remaining toxicity mass, ``normal`` the rest; harassment
types come from the matching labels. The mapping is documented in the baseline report.
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

from hhd.schemas import HARASS_TYPES, TARGET_GROUPS, ScoreRecord

DETOXIFY_UNBIASED_ID = "unitary/unbiased-toxic-roberta"
OMNI_MODEL = "omni-moderation-latest"


def _severity(p: float) -> dict[str, float]:
    level = 0 if p < 0.3 else 1 if p < 0.6 else 2 if p < 0.85 else 3
    return {str(i): (1.0 if i == level else 0.0) for i in range(4)}


def _record(
    idx: int,
    model_version: str,
    *,
    toxic: float,
    hate: float,
    harass: dict[str, float],
    latency_ms: float,
) -> ScoreRecord:
    toxic = float(np.clip(toxic, 0.0, 1.0))
    hate = float(np.clip(hate, 0.0, 1.0))
    offensive = max(0.0, toxic - hate)
    normal = max(0.0, 1.0 - max(toxic, hate))
    total = hate + offensive + normal or 1.0
    return ScoreRecord(
        post_id=str(idx),
        model_version=model_version,
        hate3={"hate": hate / total, "offensive": offensive / total, "normal": normal / total},
        toxic=toxic,
        harass_type={k: float(np.clip(harass.get(k, 0.0), 0.0, 1.0)) for k in HARASS_TYPES},
        target={k: (hate if k == "other" else (1.0 - hate if k == "none" else 0.0)) for k in TARGET_GROUPS},
        severity=_severity(max(toxic, hate)),
        latency_ms=latency_ms,
    )


class DetoxifyScorer:
    """Detoxify ``unbiased`` (Jigsaw Unintended Bias winner architecture) via transformers."""

    def __init__(
        self,
        model_id: str = DETOXIFY_UNBIASED_ID,
        *,
        max_length: int = 128,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        self.model_id = model_id
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size
        self.model_version = "detoxify:unbiased"
        self._tokenizer: Any = None
        self._model: Any = None
        self._labels: list[str] = []

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id).to(self.device).eval()
        id2label = self._model.config.id2label
        self._labels = [str(id2label[i]).lower() for i in range(len(id2label))]

    def _probs(self, texts: list[str]) -> np.ndarray:
        import torch

        self._ensure_loaded()
        out: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self._tokenizer(
                    texts[i : i + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self._model(**enc).logits.float().cpu().numpy()
                out.append(1.0 / (1.0 + np.exp(-logits)))  # multi-label sigmoid
        return np.concatenate(out) if out else np.zeros((0, len(self._labels)))

    def score_texts(self, texts: list[str]) -> list[ScoreRecord]:
        t0 = time.perf_counter()
        probs = self._probs(list(texts))
        per_item = (time.perf_counter() - t0) * 1000.0 / max(len(texts), 1)
        col = {name: i for i, name in enumerate(self._labels)}

        def get(row: np.ndarray, name: str) -> float:
            return float(row[col[name]]) if name in col else 0.0

        records = []
        for i, row in enumerate(probs):
            records.append(
                _record(
                    i,
                    self.model_version,
                    toxic=get(row, "toxicity"),
                    hate=get(row, "identity_attack"),
                    harass={
                        "insult": get(row, "insult"),
                        "threat": get(row, "threat"),
                        "sexual_harassment": get(row, "sexual_explicit"),
                        "identity_attack": get(row, "identity_attack"),
                    },
                    latency_ms=per_item,
                )
            )
        return records


class OmniModerationScorer:
    """OpenAI ``omni-moderation-latest``. Batches up to 32 inputs per request."""

    def __init__(self, api_key: str | None = None, model: str = OMNI_MODEL, batch_size: int = 32) -> None:
        key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("HHD_OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "omni-moderation needs OPENAI_API_KEY (or HHD_OPENAI_API_KEY); the endpoint is free but keyed"
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=key)
        self.model = model
        self.batch_size = batch_size
        self.model_version = f"openai:{model}"

    def score_texts(self, texts: list[str]) -> list[ScoreRecord]:
        records: list[ScoreRecord] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start : start + self.batch_size])
            t0 = time.perf_counter()
            resp = self._call(chunk)
            per_item = (time.perf_counter() - t0) * 1000.0 / max(len(chunk), 1)
            for j, res in enumerate(resp.results):
                s = res.category_scores.model_dump(by_alias=True)
                hate = max(s.get("hate", 0.0), s.get("hate/threatening", 0.0))
                harassment = max(s.get("harassment", 0.0), s.get("harassment/threatening", 0.0))
                threat = max(s.get("harassment/threatening", 0.0), s.get("hate/threatening", 0.0), s.get("violence", 0.0))
                records.append(
                    _record(
                        start + j,
                        self.model_version,
                        toxic=max(hate, harassment),
                        hate=hate,
                        harass={
                            "insult": s.get("harassment", 0.0),
                            "threat": threat,
                            "sexual_harassment": s.get("sexual", 0.0),
                            "identity_attack": hate,
                        },
                        latency_ms=per_item,
                    )
                )
        return records

    def _call(self, chunk: list[str]) -> Any:
        delay = 2.0
        for attempt in range(5):
            try:
                return self._client.moderations.create(model=self.model, input=chunk)
            except Exception:  # rate limits on the free tier: back off and retry
                if attempt == 4:
                    raise
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")


__all__ = ["DetoxifyScorer", "OmniModerationScorer", "DETOXIFY_UNBIASED_ID", "OMNI_MODEL"]
