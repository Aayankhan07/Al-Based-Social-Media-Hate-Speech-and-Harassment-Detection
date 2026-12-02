"""Prompt construction for the Policy reasoner (stage 5).

`build_messages` is pure (no I/O) so it can be unit-tested; `load_policy`
does the one file read. The output JSON schema lives in `schema.json` next to
this module and is loaded once at import time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from hhd.schemas import PostRecord, ScoreRecord

SCHEMA_PATH = Path(__file__).with_name("schema.json")
OUTPUT_SCHEMA: dict = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

DEFAULT_POLICY_VERSION = "policy-1.0.0"

_HEADER_VERSION_RE = re.compile(r"Moderation policy v(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
_STATUS_VERSION_RE = re.compile(r"\*\*Status:\*\*[^\n]*?v(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
CLAUSE_ID_RE = re.compile(r"^- ([HROEC]\d+)\.", re.MULTILINE)


def _to_semver(raw: str) -> str:
    parts = raw.split(".")
    while len(parts) < 3:
        parts.append("0")
    return "policy-" + ".".join(parts[:3])


def parse_policy_version(text: str) -> str:
    """Return a `policy-X.Y.Z` string from the policy header, falling back to the default."""
    head = text[:2000]
    m = _HEADER_VERSION_RE.search(head) or _STATUS_VERSION_RE.search(head)
    if not m:
        return DEFAULT_POLICY_VERSION
    return _to_semver(m.group(1))


def load_policy(path: str | Path) -> tuple[str, str]:
    """Read the policy file and return (text, version)."""
    text = Path(path).read_text(encoding="utf-8")
    return text, parse_policy_version(text)


def policy_clause_ids(policy_text: str) -> set[str]:
    """Clause ids defined in the policy (H1..., R1..., O1..., E1..., C1...) plus 'none'."""
    ids = set(CLAUSE_ID_RE.findall(policy_text))
    ids.add("none")
    return ids


SYSTEM_TEMPLATE = """You are the Policy reasoner of a hate speech and harassment moderation cascade.
You judge one post at a time against the moderation policy below and answer with a single JSON object only.

## Output contract
- Output only JSON. No prose, no markdown, no code fences, nothing before or after the object.
- The object must validate against this JSON schema:
{schema}
- Cite exactly one clause id in `policy_clause` (an H or R clause when `violation` is true; an E or O clause, or "none", otherwise).
- `category` is "hate" for H clauses, "harassment" for R clauses, "offensive" for O clauses and "none" otherwise.
- `violation` is true only for H and R clauses.
- `target` lists protected attributes from D4 only; use an empty list or ["none"] when none is involved.
- `rationale` is one sentence that names the target, the attack type and the clause, quoting at most the decisive span.
- `spans` (optional) lists up to five short substrings copied exactly from POST_RAW that decided the label; use an empty list when nothing in the post is hostile.

## How to decide
Follow the decision procedure in section 9 of the policy, step by step and in order:
identify the target first (C5), apply the context rules C1 to C8 (never count second-person address as evidence, C4),
test the exceptions E1 to E6 in order and stop at the first that applies, then choose the single most specific
content clause, set category and violation from the clause family, severity from D6 and the clause, and confidence
in [0, 1] (at most 0.5 when context is missing, in-group membership is unclear or a stereotype's hostile reading is not dominant).
Be deterministic; this is run at temperature 0.

## Moderation policy
{policy}
"""


def _fast_tier_hint(score: ScoreRecord) -> dict:
    return {
        "model_version": score.model_version,
        "risk": round(score.risk, 3),
        "hate3": {k: round(v, 3) for k, v in score.hate3.items()},
        "toxic": round(score.toxic, 3),
        "harass_type": {k: round(v, 3) for k, v in score.harass_type.items()},
        "top_target": score.top_target,
        "target": {k: round(v, 3) for k, v in score.target.items() if v >= 0.1},
        "severity": {k: round(v, 3) for k, v in score.severity.items()},
    }


def build_messages(
    policy_text: str,
    post: PostRecord,
    parent_text: str | None,
    thread_summary: str | None,
    score: ScoreRecord | None,
) -> tuple[str, list[dict]]:
    """Return (system_prompt, messages) for a chat-style provider. Pure function.

    ``score`` may be ``None`` to judge the text alone (LLM-only evaluation), which keeps the
    prompt independent of any encoder so cached reasoner answers can be reused across encoders.
    """
    system = SYSTEM_TEMPLATE.format(
        schema=json.dumps(OUTPUT_SCHEMA, indent=2, sort_keys=True),
        policy=policy_text.strip(),
    )

    lines: list[str] = [
        f"PLATFORM: {post.platform}",
        f"POST_ID: {post.post_id}",
        f"IS_REPLY: {'yes' if post.reply_parent else 'no'}",
        "",
        "POST_RAW:",
        post.text,
        "",
        "POST_NORMALISED:",
        post.text_norm if post.text_norm is not None else post.text,
        "",
        "PARENT_POST:",
        parent_text if parent_text else "(unavailable; apply C7 if the post is ambiguous)",
        "",
        "THREAD_SUMMARY:",
        thread_summary if thread_summary else "(none)",
        "",
    ]
    if score is not None:
        lines += [
            "FAST_TIER_SCORES (fast-tier hint only; do not treat as ground truth):",
            json.dumps(_fast_tier_hint(score), separators=(",", ":"), sort_keys=True),
        ]
    else:
        lines += ["FAST_TIER_SCORES:", "(not provided; judge from the text alone)"]
    lines += [
        "",
        "Apply the policy's section 9 decision procedure and reply with only the JSON object.",
    ]
    messages = [{"role": "user", "content": "\n".join(lines)}]
    return system, messages


__all__ = [
    "OUTPUT_SCHEMA",
    "SCHEMA_PATH",
    "DEFAULT_POLICY_VERSION",
    "CLAUSE_ID_RE",
    "build_messages",
    "load_policy",
    "parse_policy_version",
    "policy_clause_ids",
]
