"""Stage 2: text normalisation.

Folds the cheap obfuscations the fast tier would otherwise miss (homoglyphs,
leetspeak, letter spacing, repeated characters, zero-width characters) while
preserving case so the raw text stays readable for reviewers.
"""

from __future__ import annotations

import hashlib
import itertools
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from langdetect import DetectorFactory, LangDetectException, detect

from hhd.schemas import PostRecord

DetectorFactory.seed = 0

# Zero-width and invisible formatting characters that are used to break tokens.
_ZERO_WIDTH_RE = re.compile("[​‌‍‎‏⁠⁡⁢⁣⁤﻿­᠎]")

# Common Cyrillic / Greek / other lookalikes mapped onto Latin letters.
# NFKC already folds fullwidth and mathematical variants, so only true confusables are listed.
CONFUSABLES: dict[str, str] = {
    # Cyrillic lowercase
    "а": "a",  # а
    "е": "e",  # е
    "о": "o",  # о
    "р": "p",  # р
    "с": "c",  # с
    "у": "y",  # у
    "х": "x",  # х
    "і": "i",  # і
    "ј": "j",  # ј
    "һ": "h",  # һ
    "ԁ": "d",  # ԁ
    "ԛ": "q",  # ԛ
    "ԝ": "w",  # ԝ
    "ѕ": "s",  # ѕ
    "г": "r",  # г (visually close to r)
    "н": "h",  # н
    "т": "t",  # т
    "к": "k",  # к
    "м": "m",  # м
    "в": "b",  # в
    # Cyrillic uppercase
    "А": "A",
    "В": "B",
    "Е": "E",
    "К": "K",
    "М": "M",
    "Н": "H",
    "О": "O",
    "Р": "P",
    "С": "C",
    "Т": "T",
    "Х": "X",
    "І": "I",
    "Ј": "J",
    "Һ": "H",
    "Ѕ": "S",
    # Greek
    "α": "a",  # α
    "ε": "e",  # ε
    "ι": "i",  # ι
    "κ": "k",  # κ
    "ν": "v",  # ν
    "ο": "o",  # ο
    "ρ": "p",  # ρ
    "τ": "t",  # τ
    "υ": "u",  # υ
    "χ": "x",  # χ
    "Α": "A",
    "Β": "B",
    "Ε": "E",
    "Ζ": "Z",
    "Η": "H",
    "Ι": "I",
    "Κ": "K",
    "Μ": "M",
    "Ν": "N",
    "Ο": "O",
    "Ρ": "P",
    "Τ": "T",
    "Υ": "Y",
    "Χ": "X",
    # Latin extended and symbols that read as plain letters
    "ı": "i",  # dotless i
    "ɐ": "a",
    "ɡ": "g",
    "ᴀ": "a",
    "ᴇ": "e",
    "ɴ": "n",
    "ᴏ": "o",
    "ᴛ": "t",
    "ℓ": "l",
    "ß": "ss",
}
_CONFUSABLE_TABLE = str.maketrans(CONFUSABLES)

LEET_MAP: dict[str, str] = {"@": "a", "3": "e", "1": "l", "0": "o", "$": "s"}
_LEET_TABLE = str.maketrans(LEET_MAP)
_LEET_TOKEN_RE = re.compile(r"[A-Za-z@$013]*[A-Za-z][A-Za-z@$013]*")
_ORDINAL_RE = re.compile(r"^\d+(st|nd|rd|th)$", re.IGNORECASE)

_REPEAT_RE = re.compile(r"(.)\1{2,}", re.DOTALL)
_SPACED_LOWER_RE = re.compile(r"(?<![^\s])(?:[a-z@$013] ){2,}[a-z@$013](?![^\s.,!?;:])")
_SPACED_UPPER_RE = re.compile(r"(?<![^\s])(?:[A-Z@$013] ){2,}[A-Z@$013](?![^\s.,!?;:])")
_WS_RE = re.compile(r"\s+")


def _fold_leet_token(match: re.Match[str]) -> str:
    token = match.group(0)
    if _ORDINAL_RE.match(token):
        return token
    if not any(ch in LEET_MAP for ch in token):
        return token
    return token.translate(_LEET_TABLE)


def _join_spaced(match: re.Match[str]) -> str:
    return match.group(0).replace(" ", "")


_WORD_WITH_REPEAT_RE = re.compile(r"[A-Za-z]*([A-Za-z])\1{2,}[A-Za-z]*")
_RUN_RE = re.compile(r"([A-Za-z])\1{2,}")
_MAX_RUNS = 4  # 2**4 candidate spellings at most


@lru_cache(maxsize=1)
def _vocabulary() -> frozenset[str]:
    """Lower-case English word list (the whole-word entries of the RoBERTa BPE vocabulary,
    shipped as ``words.txt``). Empty if the file is missing, which falls back to two letters."""
    path = Path(__file__).with_name("words.txt")
    if not path.exists():
        return frozenset()
    return frozenset(w for w in path.read_text(encoding="utf-8").split() if w)


def _fold_repeat_word(match: re.Match[str]) -> str:
    """``disguuusting`` -> ``disgusting``, ``shoullld`` -> ``should``.

    Each run of three or more identical letters collapses to two or one letters; the first
    candidate found in the word list wins, two letters first, so ``goood`` becomes ``good``
    and not ``god``. Unknown words keep two letters, so real doubles are never destroyed.
    """
    word = match.group(0)
    runs = list(_RUN_RE.finditer(word))
    double = _RUN_RE.sub(r"\1\1", word)
    vocab = _vocabulary()
    if not vocab or len(runs) > _MAX_RUNS:
        return double
    for lengths in itertools.product((2, 1), repeat=len(runs)):
        out, pos = [], 0
        for run, n in zip(runs, lengths, strict=True):
            out.append(word[pos : run.start()] + run.group(1) * n)
            pos = run.end()
        candidate = "".join(out) + word[pos:]
        if candidate.lower() in vocab:
            return candidate
    return double


def normalise_text(text: str) -> str:
    """Return a folded copy of ``text`` (case preserved)."""
    out = _ZERO_WIDTH_RE.sub("", text)
    out = unicodedata.normalize("NFKC", out)
    out = out.translate(_CONFUSABLE_TABLE)
    out = _SPACED_LOWER_RE.sub(_join_spaced, out)
    out = _SPACED_UPPER_RE.sub(_join_spaced, out)
    out = _LEET_TOKEN_RE.sub(_fold_leet_token, out)
    out = _WORD_WITH_REPEAT_RE.sub(_fold_repeat_word, out)
    out = _REPEAT_RE.sub(r"\1\1", out)
    out = _WS_RE.sub(" ", out).strip()
    return out


def detect_lang(text: str) -> str:
    """ISO 639-1 code from langdetect, ``"und"`` when it cannot decide."""
    if not text or not any(ch.isalpha() for ch in text):
        return "und"
    try:
        return detect(text)
    except LangDetectException:
        return "und"


def dedupe_key(text: str) -> str:
    """sha1 of the normalised, lower-cased, whitespace-collapsed text."""
    canon = _WS_RE.sub(" ", normalise_text(text).lower()).strip()
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()


def normalise_post(post: PostRecord) -> PostRecord:
    """Return a copy of ``post`` with ``text_norm`` and ``lang`` filled in."""
    norm = normalise_text(post.text)
    return post.model_copy(update={"text_norm": norm, "lang": detect_lang(norm)})


__all__ = ["CONFUSABLES", "LEET_MAP", "normalise_text", "detect_lang", "dedupe_key", "normalise_post"]
