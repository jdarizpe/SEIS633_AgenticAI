"""Deterministic compliance rules (code as judge).

Everything that decides an outcome lives here and is plain Python: exact
amount comparisons, limit-basis matching, policy-term checks, cross-form
consistency and the scoring/threshold rule. The LLM never decides these.
Missing or ambiguous values produce ``unknown``; nothing is invented.
"""

from __future__ import annotations

import operator as op
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from typing import Iterable

from agent.extraction import field_value, normalise_text
from agent.state import CoverageEvidence, Requirement, RequirementResult

OPERATORS = {">=": op.ge, ">": op.gt, "<=": op.le, "<": op.lt, "==": op.eq}
CONSISTENCY_FIELDS = ("loan_reference", "named_insured", "property_name", "policy_reference", "policy_term", "currency")


class RuleError(ValueError):
    """A rule could not be applied because its inputs violate the contract."""


def format_usd(amount: Decimal | None) -> str:
    if amount is None:
        return "not stated"
    return f"${amount:,.0f}" if amount == amount.to_integral_value() else f"${amount:,.2f}"


# --------------------------------------------------------------------------- policy term
def parse_policy_term(text: str | None) -> tuple[date, date] | None:
    """Parse 'MM/DD/YYYY - MM/DD/YYYY' (or ISO dates). Returns None if not parseable."""
    if not text:
        return None
    parts = re.split(r"\s+(?:-|–|to)\s+", text.strip())
    if len(parts) != 2:
        return None
    parsed = []
    for part in parts:
        for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
            try:
                parsed.append(datetime.strptime(part.strip(), fmt).date())
                break
            except ValueError:
                continue
    if len(parsed) != 2 or parsed[1] <= parsed[0]:
        return None
    return parsed[0], parsed[1]


def policy_in_force(term_text: str | None, review_date: date) -> tuple[bool | None, str]:
    term = parse_policy_term(term_text)
    if term is None:
        return None, f"policy term {term_text!r} could not be read"
    start, end = term
    if start <= review_date < end:
        return True, f"policy term {start.isoformat()} to {end.isoformat()} covers {review_date.isoformat()}"
    return False, f"policy term {start.isoformat()} to {end.isoformat()} does not cover {review_date.isoformat()}"


# --------------------------------------------------------------------------- consistency
@dataclass
class Discrepancy:
    item: str
    form_22: str | None
    form_11: str | None
    citations: list[str]

    def describe(self) -> str:
        if self.form_22 is None and self.form_11 is None:
            return self.item
        return f"{self.item}: Form 22 = {self.form_22 or 'missing'}; Form 11 = {self.form_11 or 'missing'}"


def _coverage_key(e: CoverageEvidence) -> tuple[str, str]:
    return (e.coverage_code or normalise_text(e.coverage_type), normalise_text(e.limit_basis))


def check_consistency(
    fields_22: dict, fields_11: dict, evidence_22: list[CoverageEvidence], evidence_11: list[CoverageEvidence]
) -> list[Discrepancy]:
    """Compare the two forms field-by-field and row-by-row. Any difference is a discrepancy.

    A value stated on one form but missing or 'not stated' on the other is a
    discrepancy too (conservative: the forms must agree before extraction).
    """
    discrepancies: list[Discrepancy] = []
    for name in CONSISTENCY_FIELDS:
        a, b = field_value(fields_22, name), field_value(fields_11, name)
        if normalise_text(a) != normalise_text(b):
            discrepancies.append(Discrepancy(name.replace("_", " "), a, b, []))
    for form, evidence in (("Form 22", evidence_22), ("Form 11", evidence_11)):
        keys = [_coverage_key(e) for e in evidence]
        for e in evidence:
            if keys.count(_coverage_key(e)) > 1:
                discrepancies.append(
                    Discrepancy(f"{e.coverage_type} listed more than once on {form}", None, None, [e.citation])
                )
    rows_22 = {_coverage_key(e): e for e in evidence_22}
    rows_11 = {_coverage_key(e): e for e in evidence_11}
    for key in sorted(set(rows_22) | set(rows_11)):
        row_22, row_11 = rows_22.get(key), rows_11.get(key)
        present = [row for row in (row_22, row_11) if row is not None]
        label = f"{present[0].coverage_type} ({present[0].limit_basis or 'no basis'})"
        if row_22 is None or row_11 is None:
            discrepancies.append(
                Discrepancy(label, row_22.amount_text if row_22 else None, row_11.amount_text if row_11 else None,
                            [row.citation for row in present])
            )
        elif row_22.amount_status != row_11.amount_status or row_22.amount != row_11.amount:
            discrepancies.append(
                Discrepancy(label, row_22.amount_text, row_11.amount_text, [row_22.citation, row_11.citation])
            )
    return discrepancies


# --------------------------------------------------------------------------- requirements
def evaluate_requirement(requirement: Requirement, evidence: Iterable[CoverageEvidence]) -> RequirementResult:
    """Compare one requirement against case evidence. Returns met / not_met / unknown."""
    compare = OPERATORS.get(requirement.operator)
    if compare is None:
        raise RuleError(f"unsupported operator {requirement.operator!r} on {requirement.requirement_id}")

    def result(status: str, reason: str, amount: Decimal | None = None, cites: list[str] | None = None):
        return RequirementResult(
            requirement_id=requirement.requirement_id,
            coverage_code=requirement.coverage_code,
            coverage_type=requirement.coverage_type,
            limit_basis=requirement.limit_basis,
            operator=requirement.operator,
            required_amount=requirement.amount,
            status=status,
            evidence_amount=amount,
            reason=reason,
            citations=[requirement.citation] + list(cites or []),
        )

    by_code = [e for e in evidence if e.coverage_code == requirement.coverage_code]
    if not by_code:
        return result("unknown", f"no {requirement.coverage_type} evidence found in the submission")
    cites = [e.citation for e in by_code]
    by_basis = [e for e in by_code if normalise_text(e.limit_basis) == normalise_text(requirement.limit_basis)]
    if not by_basis:
        bases = ", ".join(sorted({e.limit_basis or "none" for e in by_code}))
        return result(
            "unknown",
            f"limit basis mismatch: required {requirement.limit_basis}, form shows {bases}",
            cites=cites,
        )
    stated = [e for e in by_basis if e.amount_status == "stated"]
    if len(stated) != len(by_basis):
        return result("unknown", f"{requirement.coverage_type} amount is not stated or unreadable", cites=cites)
    amounts = {e.amount for e in stated}
    if len(amounts) != 1:
        return result("unknown", f"conflicting {requirement.coverage_type} amounts in evidence", cites=cites)
    currencies = {(e.currency or "").upper() for e in stated}
    if currencies != {requirement.currency.upper()}:
        return result("unknown", f"currency {sorted(currencies)} does not match {requirement.currency}", cites=cites)
    amount = amounts.pop()
    if amount is None:  # defensive: stated evidence always carries an amount
        return result("unknown", f"{requirement.coverage_type} amount missing", cites=cites)
    met = compare(amount, requirement.amount)
    relation = "meets" if met else "does not meet"
    reason = (
        f"{format_usd(amount)} {relation} required {requirement.operator} {format_usd(requirement.amount)} "
        f"({requirement.limit_basis})"
    )
    return result("met" if met else "not_met", reason, amount, cites)


@dataclass
class Score:
    applicable: int
    met: int
    not_met: int
    unknown: int
    threshold: Fraction

    @property
    def resolved(self) -> bool:
        return self.unknown == 0

    @property
    def ratio(self) -> Fraction | None:
        return Fraction(self.met, self.applicable) if self.applicable else None

    @property
    def category(self) -> str:
        """all_met | none_met | at_or_above_threshold | below_threshold | unresolved | no_requirements"""
        if not self.applicable:
            return "no_requirements"
        if not self.resolved:
            return "unresolved"
        if self.met == self.applicable:
            return "all_met"
        if self.met == 0:
            return "none_met"
        ratio = Fraction(self.met, self.applicable)
        return "at_or_above_threshold" if ratio >= self.threshold else "below_threshold"

    def to_dict(self) -> dict:
        ratio = self.ratio
        return {
            "applicable": self.applicable,
            "met": self.met,
            "not_met": self.not_met,
            "unknown": self.unknown,
            "percent_met": None if ratio is None else round(float(ratio) * 100, 1),
            "threshold_percent": round(float(self.threshold) * 100, 1),
            "category": self.category,
            "final": self.resolved,
        }


def score(results: list[RequirementResult], threshold: float) -> Score:
    """Equal-weight scoring. Only final when no requirement is unknown."""
    return Score(
        applicable=len(results),
        met=sum(r.status == "met" for r in results),
        not_met=sum(r.status == "not_met" for r in results),
        unknown=sum(r.status == "unknown" for r in results),
        threshold=Fraction(str(threshold)),
    )
