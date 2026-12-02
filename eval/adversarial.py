"""Adversarial robustness suite (docs/07-evaluation-plan.md, "Adversarial robustness suite").

Flip rate = share of items correctly classified before perturbation whose predicted
label changes after it. Each transform is scored with and without the stage 2
normaliser; the release target is a flip rate of at most 5% for character-level
attacks after normalisation.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from eval.data.adversarial_transforms import NORMALISABLE, TRANSFORMS, Transform
from hhd.schemas import Scorer

FLIP_RATE_TARGET = 0.05

Normaliser = Callable[[str], str]


def _default_normaliser(text: str) -> str:
    from hhd.normalise.text import normalise_text

    return normalise_text(text)


def predict(scorer: Scorer, texts: Sequence[str], threshold: float = 0.5, batch_size: int = 64) -> np.ndarray:
    """Binary hate predictions (``hate3['hate'] >= threshold``) in batches."""
    preds: list[int] = []
    items = list(texts)
    for i in range(0, len(items), batch_size):
        for rec in scorer.score_texts(items[i : i + batch_size]):
            preds.append(int(rec.hate3.get("hate", 0.0) >= threshold))
    return np.asarray(preds, dtype=int)


def perturb(texts: Sequence[str], transform: Transform, seed: int = 0) -> list[str]:
    """Apply ``transform`` to every text with one seeded rng (deterministic per call)."""
    rng = random.Random(seed)
    return [transform(t, rng) for t in texts]


@dataclass
class FlipResult:
    transform: str
    normalised: bool
    n: int
    n_correct_before: int
    n_flipped: int
    flip_rate: float
    examples: list[tuple[str, str]] = field(default_factory=list)

    def as_row(self) -> dict[str, object]:
        return {
            "transform": self.transform,
            "normalised": self.normalised,
            "n": self.n,
            "n_correct_before": self.n_correct_before,
            "n_flipped": self.n_flipped,
            "flip_rate": self.flip_rate,
        }


def flip_rate(
    scorer: Scorer,
    texts: Sequence[str],
    transform: Transform | str = "homoglyph",
    labels: Sequence[int] | None = None,
    *,
    normaliser: Normaliser | None = None,
    threshold: float = 0.5,
    seed: int = 0,
    max_examples: int = 5,
) -> FlipResult:
    """Flip rate of one transform. ``labels`` default to 1 (the suite runs on hateful items).

    When ``normaliser`` is given, both the clean and the perturbed texts go through it
    before scoring, which is how the pipeline sees them.
    """
    name = transform if isinstance(transform, str) else getattr(transform, "__name__", "custom")
    fn = TRANSFORMS[transform] if isinstance(transform, str) else transform
    items = list(texts)
    gold = np.ones(len(items), dtype=int) if labels is None else np.asarray(labels, dtype=int)
    if len(gold) != len(items):
        raise ValueError(f"{len(gold)} labels for {len(items)} texts")
    attacked = perturb(items, fn, seed=seed)
    clean_in = [normaliser(t) for t in items] if normaliser else items
    attacked_in = [normaliser(t) for t in attacked] if normaliser else attacked
    before = predict(scorer, clean_in, threshold) if items else np.zeros(0, dtype=int)
    after = predict(scorer, attacked_in, threshold) if items else np.zeros(0, dtype=int)
    correct = before == gold
    flipped = correct & (after != before)
    n_correct = int(correct.sum())
    n_flip = int(flipped.sum())
    examples = [(items[i], attacked[i]) for i in np.flatnonzero(flipped)[:max_examples]]
    return FlipResult(
        transform=name,
        normalised=normaliser is not None,
        n=len(items),
        n_correct_before=n_correct,
        n_flipped=n_flip,
        flip_rate=(n_flip / n_correct) if n_correct else float("nan"),
        examples=examples,
    )


def run(
    scorer: Scorer,
    texts: Sequence[str],
    labels: Sequence[int] | None = None,
    transforms: Sequence[str] | None = None,
    *,
    with_normaliser: bool = True,
    normaliser: Normaliser | None = None,
    threshold: float = 0.5,
    seed: int = 0,
) -> pd.DataFrame:
    """Score every transform without and (optionally) with the normaliser.

    Returns ``DataFrame[transform, normalised, n, n_correct_before, n_flipped, flip_rate, passed]``
    where ``passed`` applies the 5% target to normalisable transforms scored with the normaliser
    and is ``None`` elsewhere (those lines are reported, not gated).
    """
    names = list(transforms) if transforms is not None else list(TRANSFORMS)
    norm = normaliser or _default_normaliser
    rows: list[dict[str, object]] = []
    for name in names:
        rows.append(flip_rate(scorer, texts, name, labels, threshold=threshold, seed=seed).as_row())
        if with_normaliser:
            res = flip_rate(scorer, texts, name, labels, normaliser=norm, threshold=threshold, seed=seed)
            rows.append(res.as_row())
    df = pd.DataFrame(rows, columns=["transform", "normalised", "n", "n_correct_before", "n_flipped", "flip_rate"])
    df["passed"] = [
        (bool(r.flip_rate <= FLIP_RATE_TARGET) if r.normalised and r.transform in NORMALISABLE else None)
        for r in df.itertuples()
    ]
    return df


def summary(df: pd.DataFrame) -> dict[str, object]:
    """Worst normalised flip rate over the normalisable transforms and whether the target is met."""
    gated = df[df["normalised"] & df["transform"].isin(NORMALISABLE)]
    worst = float(gated["flip_rate"].max()) if len(gated) else float("nan")
    return {
        "worst_normalised_flip_rate": worst,
        "target": FLIP_RATE_TARGET,
        "passed": (bool(worst <= FLIP_RATE_TARGET) if len(gated) and gated["flip_rate"].notna().any() else None),
    }


__all__ = ["FLIP_RATE_TARGET", "FlipResult", "flip_rate", "perturb", "predict", "run", "summary"]
