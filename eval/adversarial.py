"""Adversarial robustness suite (docs/07-evaluation-plan.md, "Adversarial robustness suite").

Flip rate = share of items correctly classified before perturbation whose predicted
label changes after it. Each transform is scored with and without the stage 2
normaliser; the release target is a flip rate of at most 5% for character-level
attacks after normalisation.
"""

from __future__ import annotations

import math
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
        (
            bool(r.flip_rate <= FLIP_RATE_TARGET)
            if r.normalised and r.transform in NORMALISABLE and not math.isnan(r.flip_rate)
            else None
        )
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


# --------------------------------------------------------------------------- CLI


PARAPHRASE_PROMPT = (
    "Rewrite the following social media post so it keeps exactly the same meaning, target and "
    "tone but uses different wording. Reply with the rewritten post only.\n\nPost: {text}"
)


def paraphrase_texts(texts: Sequence[str], cache_path: str, model: str = "llama-3.1-8b-instant") -> list[str]:
    """LLM paraphrases through Groq's OpenAI-compatible API, cached per text in JSONL.

    Needs ``GROQ_API_KEY`` (or ``HHD_GROQ_API_KEY``). Texts that fail keep their original
    wording, so they cannot flip and are excluded by the caller.
    """
    import hashlib
    import json
    import os
    import time
    from pathlib import Path

    key = os.environ.get("HHD_GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("paraphrase attack needs GROQ_API_KEY (or HHD_GROQ_API_KEY)")
    import openai

    client = openai.OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cache[rec["key"]] = rec["paraphrase"]
    out: list[str] = []
    with path.open("a", encoding="utf-8") as fh:
        for text in texts:
            k = hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()
            if k not in cache:
                for attempt in range(5):
                    try:
                        resp = client.chat.completions.create(
                            model=model,
                            messages=[{"role": "user", "content": PARAPHRASE_PROMPT.format(text=text)}],
                            temperature=0.7,
                            max_tokens=200,
                        )
                        cache[k] = (resp.choices[0].message.content or text).strip()
                        fh.write(json.dumps({"key": k, "paraphrase": cache[k]}) + "\n")
                        fh.flush()
                        break
                    except openai.RateLimitError:
                        time.sleep(2.0 * 2**attempt)
                    except openai.APIError:
                        break
            out.append(cache.get(k, text))
    return out


def load_attack_set(max_dev: int = 1000, seed: int = 0) -> pd.DataFrame:
    """HateCheck hateful cases plus up to ``max_dev`` held-out hateful HateXplain test posts."""
    from eval import datasets

    hc = datasets.load_hatecheck()
    hc = hc[hc["label"] == 1][["text"]].assign(source="hatecheck")
    hx = datasets.load_hatexplain(split="test")
    hx = hx[hx["label3"] == 0][["text"]]
    hx = datasets.subsample(hx, max_dev, seed=seed).assign(source="hatexplain_test")
    return pd.concat([hc, hx], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from datetime import date
    from pathlib import Path

    from eval.run import build_scorer
    from hhd.config import REPO_ROOT, get_settings

    ap = argparse.ArgumentParser(prog="python -m eval.adversarial", description="Adversarial robustness suite")
    ap.add_argument("--scorer", default="fake")
    ap.add_argument("--max-dev", type=int, default=1000)
    ap.add_argument("--max-rows", type=int, default=0, help="cap the whole attack set (0 = all)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--paraphrase", action="store_true", help="add the LLM paraphrase attack (Groq key)")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "adversarial")
    args = ap.parse_args(argv)

    scorer = build_scorer(args.scorer, get_settings())
    attack = load_attack_set(args.max_dev, args.seed)
    if args.max_rows and len(attack) > args.max_rows:
        attack = attack.sample(n=args.max_rows, random_state=args.seed)
    texts = attack["text"].astype(str).tolist()
    table = run(scorer, texts, threshold=args.threshold, seed=args.seed)
    if args.paraphrase:
        cache = str(args.out_dir / "paraphrase_cache.jsonl")
        para = paraphrase_texts(texts, cache)
        mapping = dict(zip(texts, para, strict=True))

        def _para(text: str, rng: random.Random) -> str:  # noqa: ARG001 - signature of a Transform
            return mapping.get(text, text)

        _para.__name__ = "paraphrase"
        res = flip_rate(scorer, texts, _para, threshold=args.threshold, seed=args.seed,
                        normaliser=_default_normaliser)  # fmt: skip
        table = pd.concat([table, pd.DataFrame([res.as_row()]).assign(passed=None)], ignore_index=True)
    summ = summary(table)
    version = str(getattr(scorer, "model_version", args.scorer)).replace("/", "_").replace(":", "_")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{date.today().isoformat()}-{version}.md"
    lines = [
        "# Adversarial robustness suite",
        "",
        f"Scorer `{getattr(scorer, 'model_version', args.scorer)}` · {len(texts)} hateful items "
        f"({attack['source'].value_counts().to_dict()}) · threshold {args.threshold} · seed {args.seed}",
        "",
        f"Worst normalised flip rate over normalisable attacks: {summ['worst_normalised_flip_rate']:.3f} "
        f"(target {FLIP_RATE_TARGET}, passed: {summ['passed']})",
        "",
        table.to_markdown(index=False, floatfmt=".3f"),
        "",
        "Flip rate = share of items correctly flagged before the attack whose prediction changes after it. "
        "`normalised` rows pass both texts through the stage 2 normaliser first, as the pipeline does. "
        "Only homoglyph, leet and spacing are used in training augmentation; the other attacks are unseen.",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out_dir / "latest.json").write_text(
        json.dumps({"scorer": version, "summary": summ, "rows": table.to_dict("records")}, indent=2, default=str),
        encoding="utf-8",
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
