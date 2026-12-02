"""Explanation plausibility against HateXplain human rationales (docs/07-evaluation-plan.md).

The reasoner quotes decisive substrings in its optional ``spans`` field. They are mapped to
HateXplain's word tokens and compared with the gold rationale, which is the token-wise
average of the annotators' 0/1 masks binarised at 0.5, as in the HateXplain paper
(Mathew et al. 2021, following ERASER, DeYoung et al. 2020):

* **token-F1**: per-post precision, recall and F1 of the predicted token mask against the
  gold mask, averaged over posts.
* **IoU-F1**: contiguous runs of tokens form spans; a predicted span is a hit when its
  intersection over union with some gold span is at least 0.5. Precision and recall are
  pooled over all posts and combined into F1.

Only posts with a non-empty gold rationale count (HateXplain gives rationales for hateful
and offensive posts). A post where the reasoner quoted nothing contributes zero recall.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

_STRIP_RE = re.compile(r"^[^\w<>]+|[^\w<>]+$")


def _norm_token(tok: str) -> str:
    return _STRIP_RE.sub("", tok.lower())


def gold_mask(rationales: Any, n_tokens: int, threshold: float = 0.5) -> list[int] | None:
    """Average annotator masks and binarise; ``None`` when there is no usable rationale."""
    masks = [list(map(int, m)) for m in (rationales if rationales is not None else []) if len(m) == n_tokens]
    if not masks:
        return None
    avg = np.mean(np.asarray(masks, dtype=float), axis=0)
    out = (avg >= threshold).astype(int).tolist()
    return out if any(out) else None


def spans_to_mask(spans: Sequence[str], tokens: Sequence[str]) -> tuple[list[int], int]:
    """Mark the tokens covered by each quoted substring; returns ``(mask, n_spans_found)``.

    A span is first matched as a run of whole tokens (case and edge punctuation ignored);
    failing that, as a character substring of the space-joined post, marking every token it
    overlaps. Every occurrence is marked, since the quote does not say which one was meant.
    """
    norm = [_norm_token(t) for t in tokens]
    mask = [0] * len(tokens)
    joined = " ".join(t.lower() for t in tokens)
    starts: list[int] = []
    pos = 0
    for t in tokens:
        starts.append(pos)
        pos += len(t) + 1
    found = 0
    for span in spans:
        words = [w for w in (_norm_token(x) for x in str(span).split()) if w]
        if not words:
            continue
        hit = False
        k = len(words)
        for i in range(len(norm) - k + 1):
            if norm[i : i + k] == words:
                for j in range(i, i + k):
                    mask[j] = 1
                hit = True
        if not hit:
            needle = " ".join(str(span).lower().split())
            idx = joined.find(needle) if needle else -1
            while idx != -1:
                end = idx + len(needle)
                for j, s in enumerate(starts):
                    if s < end and s + len(tokens[j]) > idx:
                        mask[j] = 1
                hit = True
                idx = joined.find(needle, idx + 1)
        found += int(hit)
    return mask, found


def _runs(mask: Sequence[int]) -> list[tuple[int, int]]:
    """Contiguous runs of 1s as half-open ``(start, end)`` pairs."""
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, v in enumerate(list(mask) + [0]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    return out


def _iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union else 0.0


def token_prf(pred: Sequence[int], gold: Sequence[int]) -> tuple[float, float, float]:
    p, g = np.asarray(pred, dtype=int), np.asarray(gold, dtype=int)
    tp = int((p & g).sum())
    prec = tp / p.sum() if p.sum() else 0.0
    rec = tp / g.sum() if g.sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return float(prec), float(rec), float(f1)


def plausibility(
    items: Sequence[tuple[Sequence[str], Sequence[int], Sequence[str]]], iou_threshold: float = 0.5
) -> dict[str, float]:
    """Score ``(tokens, gold_mask, predicted_spans)`` triples.

    Returns token precision/recall/F1 (macro over posts), IoU-F1 (pooled spans), the share
    of posts where the reasoner quoted anything and the share of quoted spans found in the text.
    """
    n = 0
    tok_p: list[float] = []
    tok_r: list[float] = []
    tok_f: list[float] = []
    pred_spans = gold_spans = pred_hits = gold_hits = 0
    with_spans = 0
    quoted = located = 0
    for tokens, gold, spans in items:
        n += 1
        mask, found = spans_to_mask(spans, tokens)
        quoted += len([s for s in spans if str(s).strip()])
        located += found
        with_spans += int(any(str(s).strip() for s in spans))
        p, r, f = token_prf(mask, gold)
        tok_p.append(p)
        tok_r.append(r)
        tok_f.append(f)
        pr, gr = _runs(mask), _runs(gold)
        pred_spans += len(pr)
        gold_spans += len(gr)
        pred_hits += sum(1 for a in pr if any(_iou(a, b) >= iou_threshold for b in gr))
        gold_hits += sum(1 for b in gr if any(_iou(a, b) >= iou_threshold for a in pr))
    if n == 0:
        nan = float("nan")
        return {
            "n": 0.0,
            "token_precision": nan,
            "token_recall": nan,
            "token_f1": nan,
            "iou_f1": nan,
            "span_coverage": nan,
            "span_located_rate": nan,
        }
    iou_p = pred_hits / pred_spans if pred_spans else 0.0
    iou_r = gold_hits / gold_spans if gold_spans else 0.0
    iou_f1 = 2 * iou_p * iou_r / (iou_p + iou_r) if iou_p + iou_r else 0.0
    return {
        "n": float(n),
        "token_precision": float(np.mean(tok_p)),
        "token_recall": float(np.mean(tok_r)),
        "token_f1": float(np.mean(tok_f)),
        "iou_f1": float(iou_f1),
        "span_coverage": with_spans / n,
        "span_located_rate": (located / quoted) if quoted else float("nan"),
    }


__all__ = ["gold_mask", "plausibility", "spans_to_mask", "token_prf"]
