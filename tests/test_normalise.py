"""Tests for the normalisation stage (stage 2)."""

from __future__ import annotations

from hhd.normalise import dedupe_key, detect_lang, normalise_post, normalise_text
from hhd.schemas import PostRecord


def test_homoglyph_fold() -> None:
    # Cyrillic shha, a, te, ie -> latin hate
    assert normalise_text("һаtе") == "hate"


def test_single_char_spacing_repair() -> None:
    assert normalise_text("h a t e") == "hate"
    assert normalise_text("I h a t e this") == "I hate this"


def test_leetspeak_fold() -> None:
    assert normalise_text("@ss") == "ass"
    assert normalise_text("h4te") == "h4te"  # 4 is not in the fold map
    assert normalise_text("l0s3r") == "loser"


def test_zero_width_removed() -> None:
    assert normalise_text("ha​te‍﻿") == "hate"


def test_repeated_chars_collapsed_to_dictionary_word_or_two() -> None:
    assert normalise_text("sooooo goood") == "so good"  # known words fold to their spelling
    assert normalise_text("qwxxxxz") == "qwxxz"  # unknown words keep two letters


def test_case_preserved_and_nfkc() -> None:
    assert normalise_text("Hello Ｗorld") == "Hello World"


def test_dedupe_key_invariant_to_case_and_spacing() -> None:
    a = dedupe_key("You are   a [group] Hater")
    b = dedupe_key("you are a [group] hater")
    c = dedupe_key("  YOU ARE A [GROUP] HATER  ")
    assert a == b == c
    assert len(a) == 40
    assert dedupe_key("something else") != a


def test_detect_lang() -> None:
    assert detect_lang("This is a perfectly ordinary English sentence about the weather today.") == "en"
    assert detect_lang("") == "und"
    assert detect_lang("12345 !!!") == "und"


def test_normalise_post_fills_fields() -> None:
    post = PostRecord(post_id="p1", platform="dataset", author_id="a1", text="I h a t e the weather today, honestly.")
    out = normalise_post(post)
    assert out.text_norm == "I hate the weather today, honestly."
    assert out.lang == "en"
    assert out.text == post.text
    assert post.text_norm is None  # original untouched
