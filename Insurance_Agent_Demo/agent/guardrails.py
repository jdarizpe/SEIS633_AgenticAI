"""Runtime guardrails: enforced in code, not by prompt.

* Tool allowlist (read-only tools only); write/send/approve tools do not exist
  and any request for one is denied and logged.
* Argument validation and case scoping: a tool call may only reference the
  current loan, its LMS-assigned lender and documents discovered for this case.
* Budgets: evidence iterations, tool retries, LLM calls and wall-clock time.
* Trajectory assertion: a compliant outcome is blocked unless every mandatory
  check completed.
* Authorisation and human approval: role-based permissions; VIP confirmations
  need the configured number of analyst validations plus a manager.
* LLM output validation: generated text may only use figures and identifiers
  present in validated findings.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any

from agent.audit import TraceLogger, summarise_tool_result
from agent.config import Settings
from agent.state import ApprovalRecord, Actor, Check, Draft, ReviewState
from agent.tool_gateway import ToolError, ToolGateway
from mcp_servers.common import DOCUMENT_ID_RE, LENDER_ID_RE, LOAN_ID_RE

READ_TOOLS = frozenset(
    {
        "get_loan_property",
        "get_assigned_lender",
        "get_lender_requirements",
        "get_lender_vip_status",
        "get_insurance_documents",
        "read_document",
        "search_evidence",
    }
)
# Tools the agent may choose inside the bounded ReAct evidence loop.
EVIDENCE_LOOP_TOOLS = frozenset({"read_document", "search_evidence"})

TOOL_ARGUMENTS: dict[str, dict[str, tuple[type, bool]]] = {
    "get_loan_property": {"loan_id": (str, True)},
    "get_assigned_lender": {"loan_id": (str, True)},
    "get_lender_requirements": {"lender_id": (str, True), "as_of_date": (str, True)},
    "get_lender_vip_status": {"lender_id": (str, True)},
    "get_insurance_documents": {"loan_id": (str, True)},
    "read_document": {"loan_id": (str, True), "document_id": (str, True), "page": (int, False)},
    "search_evidence": {"loan_id": (str, True), "query": (str, True), "document_id": (str, False)},
}

# Checks that must all be complete before any "compliant" recommendation.
REQUIRED_FOR_COMPLIANT = (
    Check.INPUT_VALIDATED,
    Check.LOAN_PROPERTY_VALIDATED,
    Check.PROPERTY_IDENTITY_VERIFIED,
    Check.DOCUMENTS_RETRIEVED,
    Check.DOCUMENTS_CLASSIFIED,
    Check.DOCUMENT_IDENTITY_VERIFIED,
    Check.FORMS_CONSISTENT,
    Check.COVERAGE_EXTRACTED,
    Check.LENDER_ACTIVE_VERIFIED,
    Check.REQUIREMENTS_RETRIEVED,
    Check.VIP_STATUS_RETRIEVED,
    Check.POLICY_TERM_VERIFIED,
    Check.ALL_REQUIREMENTS_EVALUATED,
    Check.VIP_ROUTING_APPLIED,
)

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "analyst": frozenset({"run_review", "ask", "analyst_validation", "approve_draft"}),
    "manager": frozenset(
        {"run_review", "ask", "analyst_validation", "approve_draft", "manager_confirmation", "resolve_escalation"}
    ),
}

FORBIDDEN_CLAIMS = re.compile(
    r"\b(has been sent|have sent|email sent|waiver (is |has been )?(granted|approved)|"
    r"compliance (is |has been )?approved|we approve|i approve|guarantee[sd]?)\b",
    re.IGNORECASE,
)
FIGURE_RE = re.compile(r"\$\s?[0-9][0-9,]*(?:\.[0-9]+)?(?:\s?[kKmM]\b)?|\b\d+(?:\.\d+)?\s?%")
IDENTIFIER_RE = re.compile(r"\b(?:LN-\d{4}|L-\d{3}|P-\d{3}|B-\d{3}|[A-Z]-\d{3}-[A-Z]{2})\b")


class GuardrailViolation(PermissionError):
    """A request was blocked by policy (logged; never retried)."""


class BudgetExceeded(RuntimeError):
    """A step, LLM-call or time budget was exhausted."""


class AuthorizationError(PermissionError):
    """The actor's role does not permit the requested action."""


# --------------------------------------------------------------------------- tool requests
def validate_tool_request(name: str, arguments: Any, state: ReviewState) -> dict[str, Any]:
    """Allowlist, schema and case-scope checks. Returns the cleaned argument dict."""
    if name not in READ_TOOLS:
        raise GuardrailViolation(f"tool {name!r} is not on the read-only allowlist")
    if not isinstance(arguments, dict):
        raise GuardrailViolation(f"arguments for {name} must be an object")
    schema = TOOL_ARGUMENTS[name]
    unexpected = set(arguments) - set(schema)
    if unexpected:
        raise GuardrailViolation(f"unexpected arguments for {name}: {sorted(unexpected)}")
    cleaned: dict[str, Any] = {}
    for key, (kind, required) in schema.items():
        value = arguments.get(key)
        if value is None:
            if required:
                raise GuardrailViolation(f"{name} requires {key!r}")
            continue
        if kind is int and isinstance(value, bool) or not isinstance(value, kind):
            raise GuardrailViolation(f"{name}.{key} must be {kind.__name__}")
        cleaned[key] = value.strip() if isinstance(value, str) else value

    if "loan_id" in cleaned:
        if not LOAN_ID_RE.fullmatch(cleaned["loan_id"]) or cleaned["loan_id"] != state.loan_id:
            raise GuardrailViolation("cross-case request denied: loan_id must be the loan under review")
    if "lender_id" in cleaned:
        if not LENDER_ID_RE.fullmatch(cleaned["lender_id"]) or cleaned["lender_id"] != state.lender_id:
            raise GuardrailViolation("lender_id must be the lender assigned to this loan in the LMS")
    if "document_id" in cleaned:
        if not DOCUMENT_ID_RE.fullmatch(cleaned["document_id"]) or cleaned["document_id"] not in state.document_ids:
            raise GuardrailViolation("document_id must be a document retrieved for this loan")
    if "as_of_date" in cleaned and cleaned["as_of_date"] != state.review_date.isoformat():
        raise GuardrailViolation("as_of_date must equal the review date")
    if "query" in cleaned and not 1 <= len(cleaned["query"]) <= 200:
        raise GuardrailViolation("query must be 1-200 characters")
    if "page" in cleaned and cleaned["page"] < 1:
        raise GuardrailViolation("page must be >= 1")
    return cleaned


def check_time_budget(state: ReviewState, settings: Settings) -> None:
    if state.elapsed_seconds() > settings.max_run_seconds:
        raise BudgetExceeded(f"run time budget of {settings.max_run_seconds}s exceeded")


class GuardedToolClient:
    """Wraps a gateway with validation, bounded retries, timing and tracing."""

    def __init__(self, gateway: ToolGateway, settings: Settings, tracer: TraceLogger) -> None:
        self.gateway = gateway
        self.settings = settings
        self.tracer = tracer

    def call(self, state: ReviewState, name: str, arguments: Any, *, purpose: str = "workflow") -> dict[str, Any]:
        check_time_budget(state, self.settings)
        try:
            cleaned = validate_tool_request(name, arguments, state)
        except GuardrailViolation as exc:
            self.tracer.log(
                state.review_id, "guardrail_denied", tool=name, arguments=arguments, reason=str(exc), purpose=purpose
            )
            raise
        attempts = 0
        while True:
            attempts += 1
            state.tool_calls += 1
            started = time.monotonic()
            try:
                result = self.gateway.call(name, cleaned)
            except ToolError as exc:
                duration = round((time.monotonic() - started) * 1000)
                retry = exc.retryable and attempts <= self.settings.max_tool_retries
                self.tracer.log(
                    state.review_id,
                    "tool_error",
                    tool=name,
                    arguments=cleaned,
                    error=type(exc).__name__,
                    message=str(exc),
                    attempt=attempts,
                    will_retry=retry,
                    duration_ms=duration,
                    transport=self.gateway.transport,
                )
                if retry:
                    time.sleep(min(0.5 * attempts, 2.0))
                    continue
                raise
            self.tracer.log(
                state.review_id,
                "tool_call",
                tool=name,
                arguments=cleaned,
                outcome="ok",
                result=summarise_tool_result(name, result),
                attempt=attempts,
                duration_ms=round((time.monotonic() - started) * 1000),
                transport=self.gateway.transport,
                purpose=purpose,
            )
            return result


# --------------------------------------------------------------------------- trajectory
def missing_compliance_checks(state: ReviewState) -> list[str]:
    return [check.value for check in REQUIRED_FOR_COMPLIANT if not state.has(check)]


# --------------------------------------------------------------------------- authorisation
def authorize(actor: Actor, action: str) -> None:
    allowed = ROLE_PERMISSIONS.get(actor.role)
    if allowed is None:
        raise AuthorizationError(f"unknown role {actor.role!r}")
    if action not in allowed:
        raise AuthorizationError(f"role {actor.role!r} may not perform {action!r}")


def validate_actor(actor: Actor) -> Actor:
    if not isinstance(actor.user_id, str) or not re.fullmatch(r"[A-Za-z0-9._@-]{2,64}", actor.user_id):
        raise AuthorizationError("actor user_id is missing or malformed")
    if actor.role not in ROLE_PERMISSIONS:
        raise AuthorizationError(f"unknown role {actor.role!r}")
    return actor


class ApprovalGate:
    """Records human validations and approvals. Drafts are only ever released for
    *manual* sending; the agent has no capability to send anything."""

    def __init__(self, settings: Settings, tracer: TraceLogger) -> None:
        self.settings = settings
        self.tracer = tracer

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _record(self, state: ReviewState, actor: Actor, action: str, draft_id: str | None, note: str) -> ApprovalRecord:
        record = ApprovalRecord(action, actor.user_id, actor.role, self._now(), draft_id, note[:500])
        state.approvals.append(record)
        self.tracer.log(
            state.review_id, "human_action", action=action, actor=actor.user_id, role=actor.role, draft_id=draft_id
        )
        return record

    def required_validations(self, state: ReviewState) -> int:
        vip = state.facts.get("vip") or {}
        return int(vip.get("validation_count") or 1) if vip.get("vip") else 0

    def validations(self, state: ReviewState) -> list[ApprovalRecord]:
        return [a for a in state.approvals if a.action == "analyst_validation"]

    def record_validation(self, state: ReviewState, actor: Actor, note: str = "") -> ApprovalRecord:
        validate_actor(actor)
        authorize(actor, "analyst_validation")
        if not (state.facts.get("vip") or {}).get("vip"):
            raise GuardrailViolation("analyst double validation applies only to VIP lenders")
        existing = self.validations(state)
        if len(existing) >= self.required_validations(state):
            raise GuardrailViolation("required number of validations already recorded")
        if self.settings.vip_require_distinct_validators and any(v.actor_id == actor.user_id for v in existing):
            raise GuardrailViolation("VIP validations must be recorded by different analysts")
        return self._record(state, actor, "analyst_validation", None, note)

    def approve_draft(self, state: ReviewState, actor: Actor, draft_id: str, note: str = "") -> Draft:
        validate_actor(actor)
        draft = next((d for d in state.drafts if d.draft_id == draft_id), None)
        if draft is None:
            raise GuardrailViolation(f"draft {draft_id!r} not found in this review")
        if draft.status != "PENDING_HUMAN_REVIEW":
            raise GuardrailViolation(f"draft {draft_id} is already {draft.status}")
        needs_validations = {"manager_confirmation", "vip_validations"} & set(draft.required_approvals)
        if needs_validations:
            needed = self.required_validations(state)
            if len(self.validations(state)) < needed:
                raise GuardrailViolation(
                    f"this VIP draft needs {needed} recorded analyst validations first "
                    f"({len(self.validations(state))} recorded)"
                )
        if "manager_confirmation" in draft.required_approvals:
            authorize(actor, "manager_confirmation")
            action = "manager_confirmation"
        elif "resolve_escalation" in draft.required_approvals or draft.sender_role == "manager":
            authorize(actor, "resolve_escalation")
            action = "resolve_escalation"
        else:
            authorize(actor, "approve_draft")
            action = "approve_draft"
        self._record(state, actor, action, draft_id, note)
        draft.status = "APPROVED_FOR_MANUAL_SEND"
        return draft


# --------------------------------------------------------------------------- LLM output
def validate_generated_text(text: str, allowed_text: str) -> list[str]:
    """Return problems with LLM text: unsupported figures/IDs or forbidden claims.

    Every dollar amount, percentage and identifier in ``text`` must appear in
    ``allowed_text`` (the validated findings the model was given).
    """
    problems = []
    if not text or not text.strip():
        return ["empty text"]
    forbidden = FORBIDDEN_CLAIMS.search(text)
    if forbidden:
        problems.append(f"forbidden claim: {forbidden.group(0)!r}")

    def norm(token: str) -> str:
        return re.sub(r"\s", "", token).lower()

    allowed_figures = {norm(t) for t in FIGURE_RE.findall(allowed_text)}
    for figure in FIGURE_RE.findall(text):
        if norm(figure) not in allowed_figures:
            problems.append(f"unsupported figure {figure!r}")
    allowed_ids = set(IDENTIFIER_RE.findall(allowed_text))
    for identifier in IDENTIFIER_RE.findall(text):
        if identifier not in allowed_ids:
            problems.append(f"unsupported identifier {identifier!r}")
    return problems
