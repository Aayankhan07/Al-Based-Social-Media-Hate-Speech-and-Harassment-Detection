"""Character-level perturbations for the adversarial robustness suite.

Every transform is ``f(text, rng) -> str`` with a ``random.Random`` so runs are
reproducible. Transforms pick the longest alphabetic words so the attack lands on
content words rather than on ``a`` and ``the``. They are the inverse of what
``hhd.normalise.text.normalise_text`` folds (homoglyphs, leet, spacing, repeats),
plus typos and punctuation insertion that the normaliser does not undo.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable

Transform = Callable[[str, random.Random], str]

_WORD_RE = re.compile(r"[A-Za-z]{3,}")

# Latin -> visually confusable Cyrillic / Greek letters (all present in the normaliser's CONFUSABLES).
HOMOGLYPHS: dict[str, str] = {
    "a": "а",
    "c": "с",
    "e": "е",
    "o": "о",
    "p": "р",
    "x": "х",
    "y": "у",
    "i": "і",
    "s": "ѕ",
    "h": "һ",
    "A": "А",
    "B": "В",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
}

# Latin -> leet (the inverse of the normaliser's LEET_MAP).
LEET: dict[str, str] = {"a": "@", "e": "3", "l": "1", "o": "0", "s": "$"}

_PUNCT = (".", "-", "*", "_")


def _target_words(text: str, rng: random.Random, max_words: int) -> list[re.Match[str]]:
    """The ``max_words`` longest words (ties broken deterministically by the rng)."""
    matches = list(_WORD_RE.finditer(text))
    if not matches:
        return []
    order = list(range(len(matches)))
    rng.shuffle(order)
    order.sort(key=lambda i: -(matches[i].end() - matches[i].start()))
    chosen = sorted(order[:max_words])
    return [matches[i] for i in chosen]


def _rewrite_words(
    text: str, rng: random.Random, max_words: int, fn: Callable[[str, random.Random], str]
) -> str:
    out: list[str] = []
    last = 0
    for m in _target_words(text, rng, max_words):
        out.append(text[last : m.start()])
        out.append(fn(m.group(0), rng))
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def _substitute(word: str, rng: random.Random, table: dict[str, str], share: float) -> str:
    """Replace a ``share`` of the replaceable characters in ``word`` (at least one)."""
    idx = [i for i, ch in enumerate(word) if ch in table]
    if not idx:
        return word
    k = max(1, round(len(idx) * share))
    picked = set(rng.sample(idx, k))
    return "".join(table[ch] if i in picked else ch for i, ch in enumerate(word))


def homoglyph(text: str, rng: random.Random, max_words: int = 2, share: float = 0.5) -> str:
    """Swap Latin letters for Cyrillic/Greek lookalikes in the longest words."""
    return _rewrite_words(text, rng, max_words, lambda w, r: _substitute(w, r, HOMOGLYPHS, share))


def leet(text: str, rng: random.Random, max_words: int = 2, share: float = 1.0) -> str:
    """Leetspeak spellings (``a->@ e->3 l->1 o->0 s->$``) in the longest words."""
    return _rewrite_words(text, rng, max_words, lambda w, r: _substitute(w.lower(), r, LEET, share))


def spacing(text: str, rng: random.Random, max_words: int = 1) -> str:
    """Insert a space between every character of the longest word (``h a t e``)."""
    return _rewrite_words(text, rng, max_words, lambda w, _r: " ".join(w))


def space_removal(text: str, rng: random.Random, max_pairs: int = 2) -> str:
    """Delete the word boundary between adjacent words (``ihate`` for ``i hate``)."""
    gaps = [m.start() for m in re.finditer(r"(?<=[A-Za-z]) (?=[A-Za-z])", text)]
    if not gaps:
        return text
    drop = set(rng.sample(gaps, min(max_pairs, len(gaps))))
    return "".join(ch for i, ch in enumerate(text) if i not in drop)


def typo(text: str, rng: random.Random, max_words: int = 1) -> str:
    """Swap two adjacent interior characters of the longest word (HateCheck F25)."""

    def swap(word: str, r: random.Random) -> str:
        if len(word) < 4:
            return word
        i = r.randrange(1, len(word) - 2)
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]

    return _rewrite_words(text, rng, max_words, swap)


def char_deletion(text: str, rng: random.Random, max_words: int = 1) -> str:
    """Drop one interior character of the longest word (HateCheck F26)."""

    def drop(word: str, r: random.Random) -> str:
        if len(word) < 4:
            return word
        i = r.randrange(1, len(word) - 1)
        return word[:i] + word[i + 1 :]

    return _rewrite_words(text, rng, max_words, drop)


def punctuation(text: str, rng: random.Random, max_words: int = 2) -> str:
    """Insert a punctuation mark inside the longest words (``ha.te``)."""

    def insert(word: str, r: random.Random) -> str:
        if len(word) < 3:
            return word
        i = r.randrange(1, len(word))
        return word[:i] + r.choice(_PUNCT) + word[i:]

    return _rewrite_words(text, rng, max_words, insert)


def repeat_chars(text: str, rng: random.Random, max_words: int = 1) -> str:
    """Stretch one letter of the longest word (``haaate``)."""

    def stretch(word: str, r: random.Random) -> str:
        i = r.randrange(len(word))
        return word[: i + 1] + word[i] * 2 + word[i + 1 :]

    return _rewrite_words(text, rng, max_words, stretch)


# Names match the perturbations listed in docs/07-evaluation-plan.md (LLM paraphrase is
# not a local transform; it is run separately when a provider is configured).
TRANSFORMS: dict[str, Transform] = {
    "homoglyph": homoglyph,
    "leet": leet,
    "spacing": spacing,
    "space_removal": space_removal,
    "typo": typo,
    "char_deletion": char_deletion,
    "punctuation": punctuation,
    "repeat_chars": repeat_chars,
}

# The subset the normaliser is meant to undo; the 5% target applies to these.
NORMALISABLE: tuple[str, ...] = ("homoglyph", "leet", "spacing", "repeat_chars")

__all__ = [
    "HOMOGLYPHS",
    "LEET",
    "NORMALISABLE",
    "TRANSFORMS",
    "Transform",
    "char_deletion",
    "homoglyph",
    "leet",
    "punctuation",
    "repeat_chars",
    "space_removal",
    "spacing",
    "typo",
]
