"""Working memory for one review, plus the typed records it holds.

A :class:`ReviewState` is created fresh for every review and never shared
between reviews: quarterly reviews must not inherit earlier conclusions. The
durable record of a review is the audit trail (logs/), not this object.
"""

from __future__ import annotations

import dataclasses
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any


class Outcome(str, Enum):
    """Final disposition of a review, mapped to the Visio workflow branches."""

    COMPLIANT = "COMPLIANT"  # all requirements met, non-VIP lender
    COMPLIANT_VIP = "COMPLIANT_VIP"  # all met, VIP lender: double validation + manager
    PARTIAL_WAIVER = "PARTIAL_WAIVER"  # >= threshold met: escalate + explanation/waiver request
    PARTIAL_BELOW_THRESHOLD = "PARTIAL_BELOW_THRESHOLD"  # 0 < met < threshold: rule undefined -> human
    NON_COMPLIANT = "NON_COMPLIANT"  # no requirements met
    EVIDENCE_UNRESOLVED = "EVIDENCE_UNRESOLVED"  # missing/ambiguous coverage evidence -> human
    STOP_UNKNOWN_LOAN = "STOP_UNKNOWN_LOAN"
    STOP_LOAN_NOT_ELIGIBLE = "STOP_LOAN_NOT_ELIGIBLE"  # loan/property inactive or not in good standing
    STOP_PROPERTY_MISMATCH = "STOP_PROPERTY_MISMATCH"
    STOP_MISSING_DOCUMENTS = "STOP_MISSING_DOCUMENTS"
    STOP_DOCUMENT_REVIEW = "STOP_DOCUMENT_REVIEW"  # unreadable/unclassified/identity mismatch/policy term
    STOP_FORMS_INCONSISTENT = "STOP_FORMS_INCONSISTENT"
    STOP_LENDER_MISSING = "STOP_LENDER_MISSING"
    STOP_LENDER_INACTIVE = "STOP_LENDER_INACTIVE"
    STOP_REQUIREMENTS_UNAVAILABLE = "STOP_REQUIREMENTS_UNAVAILABLE"
    INCOMPLETE = "INCOMPLETE"  # budget exceeded or tool failure: hand to a human


# Mandatory checks, recorded in the order they complete (trajectory evidence).
class Check(str, Enum):
    INPUT_VALIDATED = "input_validated"
    LOAN_PROPERTY_VALIDATED = "loan_property_validated"
    PROPERTY_IDENTITY_VERIFIED = "property_identity_verified"
    DOCUMENTS_RETRIEVED = "documents_retrieved"
    DOCUMENTS_CLASSIFIED = "documents_classified"
    DOCUMENT_IDENTITY_VERIFIED = "document_identity_verified"
    FORMS_CONSISTENT = "forms_consistent"
    COVERAGE_EXTRACTED = "coverage_extracted"
    LENDER_ACTIVE_VERIFIED = "lender_active_verified"
    REQUIREMENTS_RETRIEVED = "requirements_retrieved"
    VIP_STATUS_RETRIEVED = "vip_status_retrieved"
    POLICY_TERM_VERIFIED = "policy_term_verified"
    ALL_REQUIREMENTS_EVALUATED = "all_requirements_evaluated"
    VIP_ROUTING_APPLIED = "vip_routing_applied"


@dataclass
class Actor:
    user_id: str
    role: str  # "analyst" | "manager"


@dataclass
class Issue:
    code: str
    severity: str  # "stop" | "review" | "info"
    message: str
    citations: list[str] = field(default_factory=list)


@dataclass
class DocumentInfo:
    document_id: str
    form_type: str  # "FORM_22" | "FORM_11" | "UNKNOWN"
    classification_confidence: float
    classification_signals: dict[str, Any]
    sha256: str
    page_count: int
    has_text_layer: bool
    fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    injection_flags: list[str] = field(default_factory=list)


@dataclass
class CoverageEvidence:
    coverage_code: str | None  # normalised taxonomy code (GL, CP, UL, FL, EB) or None
    coverage_type: str
    limit_basis: str | None
    amount: Decimal | None
    amount_status: str  # "stated" | "not_stated" | "unparseable"
    amount_text: str | None
    currency: str | None
    document_id: str
    page: int
    row_index: int | None
    raw_text: str
    source: str = "table"  # "table" (parsed schedule) | "search" (ReAct evidence loop)

    @property
    def citation(self) -> str:
        row = f":row{self.row_index}" if self.row_index else ""
        return f"DOC:{self.document_id}#p{self.page}{row}"


@dataclass
class Requirement:
    requirement_id: str
    lender_id: str
    coverage_code: str
    coverage_type: str
    limit_basis: str
    operator: str
    amount: Decimal
    currency: str
    version: str
    effective_from: str
    effective_to_exclusive: str
    citation: str


@dataclass
class RequirementResult:
    requirement_id: str
    coverage_code: str
    coverage_type: str
    limit_basis: str
    operator: str
    required_amount: Decimal
    status: str  # "met" | "not_met" | "unknown"
    evidence_amount: Decimal | None
    reason: str
    citations: list[str] = field(default_factory=list)


@dataclass
class Draft:
    draft_id: str
    kind: str
    audience: str  # "manager" | "borrower" | "lender" | "analyst"
    recipient: str
    subject: str
    body: str
    sender_role: str  # who must review and send it manually
    status: str = "PENDING_HUMAN_REVIEW"  # never "SENT": the agent cannot send
    required_approvals: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    generated_by: str = "template"  # "template" | "llm-validated"


@dataclass
class ApprovalRecord:
    action: str
    actor_id: str
    role: str
    timestamp: str
    draft_id: str | None = None
    note: str = ""


@dataclass
class ReviewState:
    loan_id: str
    submitted_property_name: str
    actor: Actor
    review_date: date
    review_id: str = field(default_factory=lambda: f"RV-{uuid.uuid4().hex[:12]}")
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    started_monotonic: float = field(default_factory=time.monotonic)
    tool_transport: str = ""
    facts: dict[str, Any] = field(default_factory=dict)
    documents: list[DocumentInfo] = field(default_factory=list)
    evidence: list[CoverageEvidence] = field(default_factory=list)
    requirements: list[Requirement] = field(default_factory=list)
    results: list[RequirementResult] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    completed_checks: list[str] = field(default_factory=list)
    tool_calls: int = 0
    evidence_iterations: int = 0
    llm_calls: int = 0
    score: dict[str, Any] = field(default_factory=dict)
    outcome: Outcome | None = None
    route: str = ""
    summary: str = ""
    stop_reason: str = ""
    drafts: list[Draft] = field(default_factory=list)
    approvals: list[ApprovalRecord] = field(default_factory=list)
    finished_at: str | None = None

    # --- helpers -------------------------------------------------------------
    def complete(self, check: Check) -> None:
        if check.value not in self.completed_checks:
            self.completed_checks.append(check.value)

    def has(self, check: Check) -> bool:
        return check.value in self.completed_checks

    def add_issue(self, code: str, severity: str, message: str, citations: list[str] | None = None) -> Issue:
        issue = Issue(code=code, severity=severity, message=message, citations=list(citations or []))
        self.issues.append(issue)
        return issue

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_monotonic

    @property
    def document_ids(self) -> set[str]:
        return {d.document_id for d in self.documents}

    @property
    def lender_id(self) -> str | None:
        lender = self.facts.get("lender") or {}
        return lender.get("lender_id")

    def _repr_markdown_(self) -> str:
        """Jupyter renders a review as its Markdown report."""
        from agent.orchestrator import render_report

        return render_report(self) if self.outcome else f"Review {self.review_id} for {self.loan_id} (in progress)"

    def to_dict(self) -> dict[str, Any]:
        data = _jsonable(dataclasses.asdict(self))
        data.pop("started_monotonic", None)
        return data


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Decimal):
        return str(int(value)) if value == value.to_integral_value() else str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


jsonable = _jsonable
