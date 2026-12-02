"""Audit export (JSON Lines or CSV) and the Article 17 validator.

``ART17_FIELDS`` maps each element of a DSA Article 17(3) statement of reasons
to the audit-record fields that carry it. ``validate_record`` returns the list
of problems for one exported record; an export passes only when every record
has none. ``verify_chain`` checks the ``prev_hash``/``record_hash`` chain that
makes tampering detectable.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Iterator
from typing import Any

from hhd.schemas import AuditRecord

# Article 17(3) element -> dotted field paths that must be present and non-empty.
ART17_FIELDS: dict[str, tuple[str, ...]] = {
    "a_restriction_scope_duration": ("decision.action", "restriction", "territorial_scope", "restriction_duration?"),
    "b_facts_and_circumstances": ("facts.summary", "facts.content_ref", "source", "content_ref"),
    "c_automated_means": ("automated", "automated_detection", "decided_by", "automation_detail", "model_version"),
    "d_e_ground": ("ground.basis", "ground.policy_clause", "ground.policy_version", "ground.explanation", "ground.legal_ground?"),
    "f_redress": ("redress", "redress_options", "appeal_url"),
    "identity_and_time": ("audit_id", "post_id", "platform", "policy_version", "created_at", "timestamps.decided"),
    "integrity": ("record_hash",),
}
REQUIRED_REDRESS = frozenset({"internal_appeal", "out_of_court_dispute_settlement", "judicial_redress"})
CSV_COLUMNS: tuple[str, ...] = (
    "audit_id",
    "created_at",
    "post_id",
    "platform",
    "content_ref",
    "source",
    "decided_by",
    "automated",
    "automated_detection",
    "decision",
    "restriction",
    "restriction_duration",
    "territorial_scope",
    "facts",
    "automation_detail",
    "ground",
    "redress",
    "redress_options",
    "appeal_url",
    "model_version",
    "policy_version",
    "reviewer_id",
    "timestamps",
    "supersedes",
    "prev_hash",
    "record_hash",
)
_JSON_COLUMNS = frozenset({"decision", "facts", "automation_detail", "ground", "redress_options", "timestamps"})
_BOOL_COLUMNS = frozenset({"automated", "automated_detection"})

_MISSING = object()


def _lookup(record: dict[str, Any], path: str) -> Any:
    node: Any = record
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def validate_record(record: dict[str, Any]) -> list[str]:
    """Problems with one exported record; empty when it is a complete statement of reasons.
    A path ending in ``?`` must be present as a key but may be null."""
    problems: list[str] = []
    for element, paths in ART17_FIELDS.items():
        for raw in paths:
            nullable = raw.endswith("?")
            path = raw.rstrip("?")
            value = _lookup(record, path)
            if value is _MISSING:
                problems.append(f"{element}: missing {path}")
            elif not nullable and (value is None or value == "" or value == [] or value == {}):
                problems.append(f"{element}: empty {path}")
    if record.get("automated") is False and not record.get("reviewer_id"):
        problems.append("c_automated_means: human decision without reviewer_id")
    options = record.get("redress_options")
    if isinstance(options, list) and not REQUIRED_REDRESS <= set(options):
        problems.append(f"f_redress: redress_options lacks {sorted(REQUIRED_REDRESS - set(options))}")
    if record.get("source") not in ("own_initiative", "notice", "appeal"):
        problems.append("b_facts_and_circumstances: source must be own_initiative, notice or appeal")
    return problems


def validate_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Summary: ``{"records": n, "valid": k, "invalid": [{"audit_id", "problems"}...], "ok": bool}``."""
    total = 0
    invalid: list[dict[str, Any]] = []
    for rec in records:
        total += 1
        problems = validate_record(rec)
        if problems:
            invalid.append({"audit_id": rec.get("audit_id"), "problems": problems})
    return {"records": total, "valid": total - len(invalid), "invalid": invalid, "ok": total > 0 and not invalid}


def verify_chain(records: Iterable[dict[str, Any]]) -> tuple[bool, int, str | None]:
    """Check that each record's ``prev_hash`` equals the previous ``record_hash`` and that
    ``record_hash`` matches the content. Records must be in insertion order.
    Returns (ok, records checked, audit_id of the first bad record)."""
    from hhd.audit import record_digest

    prev: str | None = None
    n = 0
    for i, rec in enumerate(records):
        n += 1
        model = AuditRecord.model_validate(rec)
        if model.record_hash != record_digest(model):
            return False, n, model.audit_id
        if i > 0 and model.prev_hash != prev:
            return False, n, model.audit_id
        prev = model.record_hash
    return True, n, None


# -- serialisation -------------------------------------------------------------


def to_jsonl(records: Iterable[AuditRecord]) -> Iterator[str]:
    for rec in records:
        yield json.dumps(rec.model_dump(mode="json"), sort_keys=True) + "\n"


def to_csv(records: Iterable[AuditRecord]) -> Iterator[str]:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
    writer.writeheader()
    yield buf.getvalue()
    for rec in records:
        buf.seek(0)
        buf.truncate()
        row = rec.model_dump(mode="json")
        flat = {
            k: json.dumps(row.get(k), sort_keys=True) if k in _JSON_COLUMNS else row.get(k) for k in CSV_COLUMNS
        }
        writer.writerow(flat)
        yield buf.getvalue()


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def parse_csv(text: str) -> list[dict[str, Any]]:
    """Inverse of ``to_csv``: nested columns are decoded from JSON, booleans restored,
    and empty optional cells read back as null."""
    out: list[dict[str, Any]] = []
    for row in csv.DictReader(io.StringIO(text)):
        rec: dict[str, Any] = {}
        for k, v in row.items():
            if k in _JSON_COLUMNS:
                rec[k] = json.loads(v) if v else None
            elif k in _BOOL_COLUMNS:
                rec[k] = v == "True"
            else:
                rec[k] = v if v != "" else None
        out.append(rec)
    return out


__all__ = [
    "ART17_FIELDS",
    "CSV_COLUMNS",
    "validate_record",
    "validate_records",
    "verify_chain",
    "to_jsonl",
    "to_csv",
    "parse_jsonl",
    "parse_csv",
]
