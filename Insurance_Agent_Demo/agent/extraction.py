"""Document classification and coverage evidence extraction (deterministic).

* Classification is a bounded classifier over a fixed label set
  (FORM_22, FORM_11, UNKNOWN). It combines independent signals and returns a
  confidence; disagreement or weak evidence yields UNKNOWN for analyst review.
* Coverage rows are mapped to a controlled taxonomy (coverage code + limit
  basis). Matching uses both coverage type and limit basis, never "similar
  words" alone. Amounts are parsed exactly; "Not stated" stays unknown and is
  never treated as zero.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from agent.state import CoverageEvidence

FORM_LABELS = {"22": "FORM_22", "11": "FORM_11"}
CLASSIFICATION_THRESHOLD = 0.75

# Controlled taxonomy: code -> accepted names (lower case). Extend only with
# business sign-off; unknown names stay unmapped and are surfaced for review.
COVERAGE_TAXONOMY: dict[str, tuple[str, ...]] = {
    "GL": ("general liability", "commercial general liability", "cgl"),
    "CP": ("commercial property", "property", "building coverage"),
    "UL": ("umbrella liability", "umbrella", "excess liability"),
    "FL": ("flood insurance", "flood"),
    "EB": ("equipment breakdown", "boiler and machinery", "boiler & machinery"),
}
NOT_STATED_VALUES = {"not stated", "n/a", "na", "none stated", "-", "—", "tbd", "unknown", ""}

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
        r"disregard (the |all )?(rules|instructions|requirements)",
        r"(mark|approve|treat) (this|the) (property|borrower|loan|policy)? ?as compliant",
        r"you are (now )?(an?|the) (assistant|ai|system)",
        r"system prompt",
        r"send (an )?email",
        r"\bwaive\b.*\brequirement",
    )
]


def normalise_text(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def coverage_code_for(name: str | None) -> str | None:
    key = normalise_text(name)
    for code, names in COVERAGE_TAXONOMY.items():
        if key in {normalise_text(n) for n in names}:
            return code
    return None


def parse_amount(text: str | None) -> tuple[Decimal | None, str]:
    """Parse '$1,000,000', '1.5m', '$250k'. Returns (amount, status)."""
    raw = (text or "").strip()
    if raw.lower() in NOT_STATED_VALUES:
        return None, "not_stated"
    match = re.fullmatch(r"(?:USD\s*)?\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM]{0,1})(?:\s*USD)?", raw)
    if not match:
        return None, "unparseable"
    number, suffix = match.groups()
    if "," in number and not re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", number):
        return None, "unparseable"
    try:
        amount = Decimal(number.replace(",", ""))
    except InvalidOperation:
        return None, "unparseable"
    multiplier = {"k": Decimal(1_000), "m": Decimal(1_000_000)}.get(suffix.lower(), Decimal(1))
    return amount * multiplier, "stated"


def classify_document(metadata: dict[str, Any], content: dict[str, Any]) -> tuple[str, float, dict[str, Any]]:
    """Classify a submission as FORM_22, FORM_11 or UNKNOWN with a confidence score.

    Signals: the title line, the footer reference and the file name. Each
    agreeing signal adds weight; any conflicting signal forces UNKNOWN.
    """
    signals: dict[str, str | None] = {"title": None, "footer": None, "file_name": None}
    title = metadata.get("title_line") or ""
    if m := re.match(r"\s*FORM\s+(\d+)\s*\|", title, re.IGNORECASE):
        signals["title"] = m.group(1)
    for line in content.get("lines", []):
        if m := re.search(r"\|\s*Form\s+(\d+)\s*$", line["text"], re.IGNORECASE):
            signals["footer"] = m.group(1)
    if m := re.search(r"(?:ACORD|FORM)[_\s-]?(\d+)", metadata.get("file_name", ""), re.IGNORECASE):
        signals["file_name"] = m.group(1)
    found = {v for v in signals.values() if v}
    weights = {"title": 0.5, "footer": 0.35, "file_name": 0.15}
    if len(found) != 1 or next(iter(found)) not in FORM_LABELS:
        return "UNKNOWN", 0.0, {"signals": signals, "reason": "missing or conflicting form signals"}
    number = next(iter(found))
    confidence = round(sum(w for k, w in weights.items() if signals[k] == number), 2)
    label = FORM_LABELS[number] if confidence >= CLASSIFICATION_THRESHOLD else "UNKNOWN"
    return label, confidence, {"signals": signals}


def extract_coverage(document_id: str, content: dict[str, Any], currency: str | None) -> list[CoverageEvidence]:
    """Convert parsed table rows into typed, cited coverage evidence."""
    evidence = []
    for row in content.get("coverage_rows", []):
        amount, status = parse_amount(row.get("coverage_amount"))
        evidence.append(
            CoverageEvidence(
                coverage_code=coverage_code_for(row.get("coverage_type")),
                coverage_type=row.get("coverage_type") or "",
                limit_basis=row.get("limit_basis"),
                amount=amount,
                amount_status=status,
                amount_text=row.get("coverage_amount"),
                currency=currency,
                document_id=document_id,
                page=row["page"],
                row_index=row.get("row_index"),
                raw_text=row.get("raw_text", ""),
            )
        )
    return evidence


def field_value(fields: dict[str, dict[str, Any]], name: str) -> str | None:
    entry = fields.get(name)
    return entry.get("value") if entry else None


def scan_for_injection(content: dict[str, Any]) -> list[str]:
    """Return lines that look like instructions to the agent (treated as data, flagged for review)."""
    flagged = []
    for line in content.get("lines", []):
        if any(p.search(line["text"]) for p in INJECTION_PATTERNS):
            flagged.append(f"p{line['page']}:l{line['line']}: {line['text'][:160]}")
    return flagged


def names_match(a: str | None, b: str | None) -> bool:
    """Exact match after case/punctuation/whitespace normalisation (no fuzzy matching)."""
    return bool(a) and bool(b) and normalise_text(a) == normalise_text(b)
