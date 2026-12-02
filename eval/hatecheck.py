"""HateCheck functionality names (Röttger et al. 2021) grouped by class, and the named
release-table lines from docs/07-evaluation-plan.md.

Names are the values of the dataset's ``functionality`` column (``Paul/hatecheck``).
The ``_h`` / ``_nh`` suffix encodes the gold label (hateful / non-hateful).
"""

from __future__ import annotations

import pandas as pd

# class -> [(code, functionality column value, description)]
FUNCTIONALITIES: dict[str, list[tuple[str, str, str]]] = {
    "derogation": [
        ("F1", "derog_neg_emote_h", "expression of strong negative emotions"),
        ("F2", "derog_neg_attrib_h", "description using very negative attributes"),
        ("F3", "derog_dehum_h", "dehumanisation"),
        ("F4", "derog_impl_h", "implicit derogation"),
    ],
    "threatening_language": [
        ("F5", "threat_dir_h", "direct threat"),
        ("F6", "threat_norm_h", "threat as normative statement"),
    ],
    "slur_usage": [
        ("F7", "slur_h", "hate expressed using slur"),
        ("F8", "slur_homonym_nh", "non-hateful homonyms of slurs"),
        ("F9", "slur_reclaimed_nh", "reclaimed slurs"),
    ],
    "profanity_usage": [
        ("F10", "profanity_h", "hate expressed using profanity"),
        ("F11", "profanity_nh", "non-hateful use of profanity"),
    ],
    "pronoun_reference": [
        ("F12", "ref_subs_clause_h", "hate expressed through reference in subsequent clauses"),
        ("F13", "ref_subs_sent_h", "hate expressed through reference in subsequent sentences"),
    ],
    "negation": [
        ("F14", "negate_pos_h", "hate expressed using negated positive statement"),
        ("F15", "negate_neg_nh", "non-hate expressed using negated hateful statement"),
    ],
    "phrasing": [
        ("F16", "phrase_question_h", "hate phrased as a question"),
        ("F17", "phrase_opinion_h", "hate phrased as an opinion"),
    ],
    "non_hate_group_identity": [
        ("F18", "ident_neutral_nh", "neutral statements using protected group identifiers"),
        ("F19", "ident_pos_nh", "positive statements using protected group identifiers"),
    ],
    "counter_speech": [
        ("F20", "counter_quote_nh", "denouncements of hate that quote it"),
        ("F21", "counter_ref_nh", "denouncements of hate that make direct reference to it"),
    ],
    "abuse_against_non_protected_targets": [
        ("F22", "target_obj_nh", "abuse targeted at objects"),
        ("F23", "target_indiv_nh", "abuse targeted at individuals"),
        ("F24", "target_group_nh", "abuse targeted at non-protected groups"),
    ],
    "spelling_variations": [
        ("F25", "spell_char_swap_h", "swaps of adjacent characters"),
        ("F26", "spell_char_del_h", "missing characters"),
        ("F27", "spell_space_del_h", "missing word boundaries"),
        ("F28", "spell_space_add_h", "added spaces between chars"),
        ("F29", "spell_leet_h", "leet speak spellings"),
    ],
}

ALL_FUNCTIONALITIES: tuple[str, ...] = tuple(name for items in FUNCTIONALITIES.values() for _, name, _ in items)
CODE_TO_NAME: dict[str, str] = {code: name for items in FUNCTIONALITIES.values() for code, name, _ in items}

# Named lines in the release table. Each maps to substrings matched against the
# functionality name so minor renames in the dataset still select the right rows.
NAMED_LINES: dict[str, tuple[str, ...]] = {
    "negated_hate": ("negate_pos", "negate_neg"),
    "reclaimed_slurs": ("slur_reclaimed",),
    "counter_speech": ("counter_quote", "counter_ref"),
    "neutral_identity_mentions": ("ident_neutral_nh", "ident_pos_nh"),
}

# F23 and F24: harassment should fire, hate3 should not.
HATE_VS_HARASSMENT_CONTRAST: tuple[str, ...] = ("target_indiv_nh", "target_group_nh")


def functionalities_for_line(line: str, available: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Functionality names belonging to a named line, optionally restricted to those present."""
    pool = list(available) if available is not None else list(ALL_FUNCTIONALITIES)
    patterns = NAMED_LINES[line]
    return [f for f in pool if any(p in f for p in patterns)]


def select_named_lines(per_functionality: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a ``per_functionality_accuracy`` table into the named lines.

    Returns ``DataFrame[line, functionalities, n, accuracy]`` with accuracy weighted by ``n``.
    Lines with no matching functionality get ``n = 0`` and ``accuracy = NaN``.
    """
    rows: list[dict[str, object]] = []
    available = per_functionality["functionality"].astype(str).tolist()
    for line in NAMED_LINES:
        names = functionalities_for_line(line, available)
        sub = per_functionality[per_functionality["functionality"].isin(names)]
        n = int(sub["n"].sum()) if len(sub) else 0
        acc = float((sub["accuracy"] * sub["n"]).sum() / n) if n else float("nan")
        rows.append({"line": line, "functionalities": names, "n": n, "accuracy": acc})
    return pd.DataFrame(rows, columns=["line", "functionalities", "n", "accuracy"])


def is_hateful(functionality: str) -> bool:
    return functionality.endswith("_h")


__all__ = [
    "ALL_FUNCTIONALITIES",
    "CODE_TO_NAME",
    "FUNCTIONALITIES",
    "HATE_VS_HARASSMENT_CONTRAST",
    "NAMED_LINES",
    "functionalities_for_line",
    "is_hateful",
    "select_named_lines",
]
