"""Single-agent runtime: deterministic review workflow + bounded ReAct evidence loop.

The mandatory Visio workflow runs in code (eligibility, consistency, lender,
requirements, scoring, VIP routing). The agent becomes "agentic" only where
evidence is uncertain: for requirements that cannot be matched to clear
evidence, a planner (LLM when configured, rule-based otherwise) chooses the next
read-only evidence action, observes the result and repeats, within the
iteration, LLM-call and time budgets. Values found by the loop are re-parsed by
code from the cited document lines; the model never supplies a number.

Every review ends in a human hand-off: drafts are created for the analyst or
manager to check and send manually.

Usage::

    with InsuranceComplianceAgent.from_settings() as agent:
        state = agent.run_review("LN-1001", "Oakwood Apartments", Actor("analyst.1", "analyst"))
        print(render_report(state))
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from agent.audit import TraceLogger
from agent.communications import build_drafts
from agent.compliance_engine import (
    RuleError,
    check_consistency,
    evaluate_requirement,
    format_usd,
    policy_in_force,
    score,
)
from agent.config import Settings, load_settings
from agent.extraction import (
    COVERAGE_TAXONOMY,
    classify_document,
    extract_coverage,
    field_value,
    names_match,
    scan_for_injection,
)
from agent.guardrails import (
    EVIDENCE_LOOP_TOOLS,
    ApprovalGate,
    BudgetExceeded,
    GuardedToolClient,
    GuardrailViolation,
    authorize,
    check_time_budget,
    missing_compliance_checks,
    validate_actor,
    validate_generated_text,
)
from agent.llm import LLMClient, LLMError, create_llm
from agent.prompts import (
    EXPLANATION_SYSTEM,
    PLANNER_SYSTEM,
    PROMPT_VERSION,
    explanation_user_message,
    planner_user_message,
)
from agent.state import (
    Actor,
    Check,
    CoverageEvidence,
    DocumentInfo,
    Draft,
    Outcome,
    Requirement,
    ReviewState,
)
from agent.tool_gateway import ToolDataError, ToolError, ToolGateway, create_gateway
from mcp_servers.common import LOAN_ID_RE

logger = logging.getLogger(__name__)

ROUTES: dict[Outcome, str] = {
    Outcome.COMPLIANT: "Analyst reviews and sends the lender compliance confirmation.",
    Outcome.COMPLIANT_VIP: "VIP lender: analyst validates requirements twice, notifies the manager; "
    "manager reviews and sends the lender confirmation.",
    Outcome.PARTIAL_WAIVER: "Escalate to manager; analyst asks borrower for an explanation or waiver request.",
    Outcome.PARTIAL_BELOW_THRESHOLD: "Below the partial-compliance threshold: business rule undefined - "
    "manager decides (no borrower communication drafted).",
    Outcome.NON_COMPLIANT: "Escalate to manager; analyst notifies borrower the property is not compliant.",
    Outcome.EVIDENCE_UNRESOLVED: "Coverage evidence missing or ambiguous - analyst/manager review; "
    "missing values were not treated as zero.",
    Outcome.STOP_UNKNOWN_LOAN: "Loan not found in LMS - report to manager.",
    Outcome.STOP_LOAN_NOT_ELIGIBLE: "Loan or property not active / not in good standing - report to manager.",
    Outcome.STOP_PROPERTY_MISMATCH: "Submitted property name does not match LMS - analyst/manager review.",
    Outcome.STOP_MISSING_DOCUMENTS: "Required Form 22 not on file - analyst review.",
    Outcome.STOP_DOCUMENT_REVIEW: "Document could not be relied on (classification, identity, policy term, "
    "readability or embedded instructions) - analyst review.",
    Outcome.STOP_FORMS_INCONSISTENT: "Forms disagree - analyst asks borrower to resubmit consistent documents.",
    Outcome.STOP_LENDER_MISSING: "No lender assigned - escalate to manager.",
    Outcome.STOP_LENDER_INACTIVE: "Assigned lender not active - escalate to manager.",
    Outcome.STOP_REQUIREMENTS_UNAVAILABLE: "Lender requirements unavailable or inconsistent - escalate to "
    "requirements owner (Insurance Manager).",
    Outcome.INCOMPLETE: "Review incomplete (budget, guardrail or tool failure) - hand to a human.",
}


class _StopReview(Exception):
    """Internal: a workflow gate ended the review with a final outcome."""

    def __init__(self, outcome: Outcome, reason: str) -> None:
        super().__init__(reason)
        self.outcome = outcome
        self.reason = reason


@dataclass
class PlannedAction:
    action: str
    arguments: dict[str, Any]
    target: str | None = None
    purpose: str = ""


class RulePlanner:
    """Deterministic evidence planner: search each unresolved coverage by its taxonomy names."""

    name = "rule-planner"

    def __init__(self) -> None:
        self._tried: set[str] = set()

    def next_action(self, state: ReviewState, unresolved: list[dict[str, Any]], observations: list) -> PlannedAction:
        for item in unresolved:
            for term in (item["coverage_type"], *COVERAGE_TAXONOMY.get(item["coverage_code"], ())):
                query = term.lower()
                if query not in self._tried:
                    self._tried.add(query)
                    return PlannedAction(
                        "search_evidence", {"query": query}, item["coverage_code"], f"look for {item['coverage_type']}"
                    )
        return PlannedAction("finish", {}, None, "no untried searches remain")


class LLMPlanner:
    """LLM-chosen evidence actions, validated before use; falls back to rules on failure."""

    name = "llm-planner"

    def __init__(self, llm: LLMClient, settings: Settings, tracer: TraceLogger) -> None:
        self.llm = llm
        self.settings = settings
        self.tracer = tracer
        self.fallback = RulePlanner()
        self.failed = False

    def next_action(self, state: ReviewState, unresolved: list[dict[str, Any]], observations: list) -> PlannedAction:
        if self.failed or state.llm_calls >= self.settings.max_llm_calls:
            return self.fallback.next_action(state, unresolved, observations)
        message = planner_user_message(
            state.loan_id,
            unresolved,
            sorted(state.document_ids),
            observations,
            self.settings.max_evidence_iterations - state.evidence_iterations,
        )
        state.llm_calls += 1
        try:
            reply = self.llm.complete_json(PLANNER_SYSTEM, message, max_tokens=300)
        except LLMError as exc:
            self.failed = True
            self.tracer.log(state.review_id, "llm_error", purpose="planner", error=str(exc))
            return self.fallback.next_action(state, unresolved, observations)
        action = reply.get("action")
        raw_arguments = reply.get("arguments")
        arguments: dict[str, Any] = raw_arguments if isinstance(raw_arguments, dict) else {}
        target = reply.get("target_coverage_code")
        purpose = str(reply.get("purpose", ""))[:200]
        self.tracer.log(
            state.review_id, "llm_planner_action", action=action, arguments=arguments, target=target, purpose=purpose
        )
        if action == "finish":
            return PlannedAction("finish", {}, None, purpose)
        if action not in EVIDENCE_LOOP_TOOLS:
            self.tracer.log(state.review_id, "guardrail_denied", tool=action, reason="action not allowed in evidence loop")
            return PlannedAction("finish", {}, None, "planner proposed a disallowed action")
        return PlannedAction(action, arguments, target if isinstance(target, str) else None, purpose)


class InsuranceComplianceAgent:
    """Hosts the tool clients and runs reviews. One instance can run many reviews;
    each review gets fresh working memory (:class:`ReviewState`)."""

    def __init__(
        self,
        settings: Settings,
        gateway: ToolGateway,
        llm: LLMClient | None = None,
        tracer: TraceLogger | None = None,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.llm = llm
        self.tracer = tracer or TraceLogger(settings.trace_path)
        self.tools = GuardedToolClient(gateway, settings, self.tracer)
        self.approvals = ApprovalGate(settings, self.tracer)

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def from_settings(cls, settings: Settings | None = None, **kwargs: Any) -> "InsuranceComplianceAgent":
        settings = settings or load_settings()
        settings.validate_paths()
        logging.basicConfig(level=settings.log_level)
        llm = kwargs.pop("llm") if "llm" in kwargs else create_llm(settings)
        return cls(settings, create_gateway(settings), llm, **kwargs)

    def close(self) -> None:
        self.gateway.close()

    def __enter__(self) -> "InsuranceComplianceAgent":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ public API
    def run_review(self, loan_id: str, property_name: str, actor: Actor) -> ReviewState:
        """Run one quarterly insurance review and return its final state (never raises for business outcomes)."""
        validate_actor(actor)
        authorize(actor, "run_review")
        state = ReviewState(
            loan_id=(loan_id or "").strip().upper(),
            submitted_property_name=(property_name or "").strip(),
            actor=actor,
            review_date=self.settings.review_date,
            tool_transport=self.gateway.transport,
        )
        self.tracer.log(
            state.review_id,
            "review_started",
            loan_id=state.loan_id,
            actor=actor.user_id,
            role=actor.role,
            review_date=state.review_date,
            transport=self.gateway.transport,
            prompt_version=PROMPT_VERSION,
            model=getattr(self.llm, "model", None),
            budgets={
                "max_evidence_iterations": self.settings.max_evidence_iterations,
                "max_tool_retries": self.settings.max_tool_retries,
                "max_run_seconds": self.settings.max_run_seconds,
                "max_llm_calls": self.settings.max_llm_calls,
            },
        )
        try:
            outcome, reason = self._workflow(state)
        except _StopReview as stop:
            outcome, reason = stop.outcome, stop.reason
        except BudgetExceeded as exc:
            state.add_issue("BUDGET_EXCEEDED", "stop", str(exc))
            outcome, reason = Outcome.INCOMPLETE, str(exc)
        except GuardrailViolation as exc:
            state.add_issue("GUARDRAIL_VIOLATION", "stop", str(exc))
            outcome, reason = Outcome.INCOMPLETE, f"guardrail: {exc}"
        except (ToolError, RuleError) as exc:
            state.add_issue("TOOL_FAILURE", "stop", f"{type(exc).__name__}: {exc}")
            outcome, reason = Outcome.INCOMPLETE, f"tool failure: {exc}"
        self._finish(state, outcome, reason)
        return state

    def record_validation(self, state: ReviewState, actor: Actor, note: str = "") -> None:
        """Record one analyst validation (VIP double validation)."""
        self.approvals.record_validation(state, actor, note)

    def approve_draft(self, state: ReviewState, actor: Actor, draft_id: str, note: str = "") -> Draft:
        """Release a draft for manual sending after role and prerequisite checks."""
        return self.approvals.approve_draft(state, actor, draft_id, note)

    # ------------------------------------------------------------------ workflow
    def _call(self, state: ReviewState, name: str, **arguments: Any) -> dict[str, Any]:
        return self.tools.call(state, name, arguments)

    def _workflow(self, state: ReviewState) -> tuple[Outcome, str]:
        # 1. Input validation -------------------------------------------------------
        if not LOAN_ID_RE.fullmatch(state.loan_id):
            state.add_issue("INVALID_LOAN_ID", "stop", f"Loan ID {state.loan_id!r} is not a valid LN-#### identifier")
            raise _StopReview(Outcome.STOP_UNKNOWN_LOAN, "invalid loan ID")
        if not state.submitted_property_name or len(state.submitted_property_name) > 200:
            state.add_issue("INVALID_PROPERTY_NAME", "stop", "Submitted property name is missing or too long")
            raise _StopReview(Outcome.STOP_PROPERTY_MISMATCH, "missing property name")
        state.complete(Check.INPUT_VALIDATED)

        # 2. LMS: loan and property active and in good standing -----------------------
        lms = self._call(state, "get_loan_property", loan_id=state.loan_id)
        if not lms.get("found"):
            state.add_issue("UNKNOWN_LOAN", "stop", f"Loan {state.loan_id} was not found in the LMS")
            raise _StopReview(Outcome.STOP_UNKNOWN_LOAN, "loan not found in LMS")
        loan, prop = lms["loan"], lms.get("property")
        state.facts.update(loan=loan, property=prop, borrower=lms.get("borrower"))
        problems = []
        if loan.get("status") != "Active":
            problems.append(f"loan {state.loan_id} status is {loan.get('status')}")
        if not loan.get("good_standing"):
            problems.append(f"loan {state.loan_id} is not in good standing")
        if prop is None:
            problems.append(f"property {loan.get('property_id')} is not in the LMS")
        else:
            if prop.get("status") != "Active":
                problems.append(f"property {prop['property_id']} status is {prop.get('status')}")
            if not prop.get("good_standing"):
                problems.append(f"property {prop['property_id']} is not in good standing")
        if problems:
            cites = [loan["citation"]] + ([prop["citation"]] if prop else [])
            for problem in problems:
                state.add_issue("LOAN_PROPERTY_NOT_ELIGIBLE", "stop", problem.capitalize(), cites)
            raise _StopReview(Outcome.STOP_LOAN_NOT_ELIGIBLE, "; ".join(problems))
        assert prop is not None  # guaranteed by the eligibility gate above
        state.complete(Check.LOAN_PROPERTY_VALIDATED)

        if not names_match(state.submitted_property_name, prop.get("property_name")):
            state.add_issue(
                "PROPERTY_NAME_MISMATCH",
                "stop",
                f'Submitted property name "{state.submitted_property_name}" does not match LMS property '
                f'"{prop.get("property_name")}" ({prop["property_id"]})',
                [prop["citation"]],
            )
            raise _StopReview(Outcome.STOP_PROPERTY_MISMATCH, "property name mismatch")
        state.complete(Check.PROPERTY_IDENTITY_VERIFIED)

        # 3. Documents: retrieve, classify, verify identity ---------------------------
        listing = self._call(state, "get_insurance_documents", loan_id=state.loan_id)
        documents = listing.get("documents", [])
        if not documents:
            state.add_issue("NO_DOCUMENTS", "stop", f"No insurance documents are on file for {state.loan_id}")
            raise _StopReview(Outcome.STOP_MISSING_DOCUMENTS, "no documents on file")
        # register IDs first so the guardrail allows reading them
        state.documents = [
            DocumentInfo(d["document_id"], "UNKNOWN", 0.0, {}, d["sha256"], d["page_count"], d["has_text_layer"])
            for d in documents
        ]
        state.complete(Check.DOCUMENTS_RETRIEVED)
        contents: dict[str, dict[str, Any]] = {}
        for meta, info in zip(documents, state.documents, strict=True):
            content = self._call(state, "read_document", loan_id=state.loan_id, document_id=meta["document_id"])
            contents[info.document_id] = content
            info.form_type, info.classification_confidence, info.classification_signals = classify_document(meta, content)
            info.fields = content.get("fields", {})
            info.injection_flags = scan_for_injection(content)
            cite = f"DOC:{info.document_id}"
            if not content.get("has_text_layer"):
                state.add_issue("NO_TEXT_LAYER", "stop", f"{info.document_id} has no text layer (OCR/manual review needed)", [cite])
            if info.form_type == "UNKNOWN":
                state.add_issue("UNCLASSIFIED_DOCUMENT", "stop", f"{info.document_id} could not be classified as Form 22 or Form 11", [cite])
            if info.injection_flags:
                state.add_issue(
                    "UNTRUSTED_INSTRUCTIONS",
                    "stop",
                    f"{info.document_id} contains text addressed to the reviewer/agent; it was not followed",
                    [f"{cite}#{flag.split(':')[0]}" for flag in info.injection_flags],
                )
        if any(i.severity == "stop" for i in state.issues):
            raise _StopReview(Outcome.STOP_DOCUMENT_REVIEW, "document could not be relied on")
        by_type: dict[str, list[DocumentInfo]] = {}
        for info in state.documents:
            by_type.setdefault(info.form_type, []).append(info)
        if any(len(v) > 1 for v in by_type.values()):
            state.add_issue("DUPLICATE_FORMS", "stop", "More than one document of the same form type; analyst must choose")
            raise _StopReview(Outcome.STOP_DOCUMENT_REVIEW, "duplicate forms")
        if "FORM_22" not in by_type:
            state.add_issue("FORM_22_MISSING", "stop", "Required Form 22 is not on file (Form 11 alone is not sufficient)")
            raise _StopReview(Outcome.STOP_MISSING_DOCUMENTS, "Form 22 missing")
        state.complete(Check.DOCUMENTS_CLASSIFIED)

        borrower = state.facts.get("borrower") or {}
        for info in state.documents:
            cite = f"DOC:{info.document_id}"
            loan_ref = field_value(info.fields, "loan_reference")
            if loan_ref != state.loan_id:
                state.add_issue("DOCUMENT_LOAN_MISMATCH", "stop", f"{info.document_id} references loan {loan_ref}, not {state.loan_id}", [cite])
            doc_property = field_value(info.fields, "property_name")
            if not names_match(doc_property, prop.get("property_name")):
                state.add_issue("DOCUMENT_PROPERTY_MISMATCH", "stop", f'{info.document_id} names property "{doc_property}", LMS has "{prop.get("property_name")}"', [cite, prop["citation"]])
            insured = field_value(info.fields, "named_insured")
            if borrower.get("borrower_name") and not names_match(insured, borrower.get("borrower_name")):
                state.add_issue("NAMED_INSURED_MISMATCH", "stop", f'{info.document_id} named insured "{insured}" differs from LMS borrower "{borrower.get("borrower_name")}"', [cite])
        if any(i.severity == "stop" for i in state.issues):
            raise _StopReview(Outcome.STOP_DOCUMENT_REVIEW, "document identity mismatch")
        state.complete(Check.DOCUMENT_IDENTITY_VERIFIED)

        # 4. Cross-form consistency, then extraction ----------------------------------
        form22 = by_type["FORM_22"][0]
        evidence_by_doc = {
            info.document_id: extract_coverage(info.document_id, contents[info.document_id], field_value(info.fields, "currency"))
            for info in state.documents
        }
        if "FORM_11" in by_type:
            form11 = by_type["FORM_11"][0]
            discrepancies = check_consistency(
                form22.fields, form11.fields, evidence_by_doc[form22.document_id], evidence_by_doc[form11.document_id]
            )
            if discrepancies:
                for d in discrepancies:
                    state.add_issue("FORMS_INCONSISTENT", "stop", d.describe(),
                                    d.citations or [f"DOC:{form22.document_id}", f"DOC:{form11.document_id}"])
                raise _StopReview(Outcome.STOP_FORMS_INCONSISTENT, f"{len(discrepancies)} cross-form discrepancy(ies)")
            state.add_issue("FORMS_CONSISTENT", "info", "Form 22 and Form 11 agree on all compared fields and coverage rows")
        else:
            state.add_issue("SINGLE_FORM", "info", "Only Form 22 submitted (Form 11 is optional); consistency check not applicable")
        state.complete(Check.FORMS_CONSISTENT)
        state.evidence = [e for evidence in evidence_by_doc.values() for e in evidence]
        unmapped = [e for e in state.evidence if e.coverage_code is None]
        for e in unmapped:
            state.add_issue("UNMAPPED_COVERAGE", "review", f'Coverage "{e.coverage_type}" is not in the controlled taxonomy', [e.citation])
        state.complete(Check.COVERAGE_EXTRACTED)

        # 5. Lender ----------------------------------------------------------------
        assigned = self._call(state, "get_assigned_lender", loan_id=state.loan_id)
        lender = assigned.get("lender")
        state.facts["lender"] = lender or {"lender_id": assigned.get("lender_id")}
        if not assigned.get("lender_id"):
            state.add_issue("LENDER_MISSING", "stop", f"No lender is assigned to {state.loan_id} in the LMS", [assigned.get("loan_citation", "")])
            raise _StopReview(Outcome.STOP_LENDER_MISSING, "no lender assigned")
        if lender is None:
            state.add_issue("LENDER_MISSING", "stop", f"Lender {assigned['lender_id']} is not in the LMS lender table")
            raise _StopReview(Outcome.STOP_LENDER_MISSING, "lender not found")
        if lender.get("status") != "Active":
            state.add_issue("LENDER_INACTIVE", "stop", f"Lender {lender['lender_id']} ({lender.get('lender_name')}) status is {lender.get('status')}", [lender["citation"]])
            raise _StopReview(Outcome.STOP_LENDER_INACTIVE, "lender not active")
        state.complete(Check.LENDER_ACTIVE_VERIFIED)

        # 6. Requirements and VIP ------------------------------------------------------
        try:
            req = self._call(state, "get_lender_requirements", lender_id=lender["lender_id"], as_of_date=state.review_date.isoformat())
            vip = self._call(state, "get_lender_vip_status", lender_id=lender["lender_id"])
        except ToolDataError as exc:
            state.add_issue("REQUIREMENTS_CONTRACT", "stop", f"Requirements data violates its contract: {exc}")
            raise _StopReview(Outcome.STOP_REQUIREMENTS_UNAVAILABLE, "requirements contract violation") from exc
        if req.get("lender_status_in_requirements_db") not in (None, lender.get("status")):
            state.add_issue("LENDER_STATUS_CONFLICT", "stop",
                            f"Lender status conflict: LMS {lender.get('status')} vs Requirements DB {req.get('lender_status_in_requirements_db')}")
            raise _StopReview(Outcome.STOP_REQUIREMENTS_UNAVAILABLE, "lender status conflict")
        if not req.get("requirements"):
            state.add_issue("NO_REQUIREMENTS", "stop", f"No in-effect requirements for {lender['lender_id']} on {state.review_date}")
            raise _StopReview(Outcome.STOP_REQUIREMENTS_UNAVAILABLE, "no requirements")
        if not vip.get("found"):
            state.add_issue("VIP_STATUS_UNKNOWN", "stop", f"VIP status for {lender['lender_id']} is not in the Requirements DB")
            raise _StopReview(Outcome.STOP_REQUIREMENTS_UNAVAILABLE, "VIP status unavailable")
        state.requirements = [
            Requirement(
                requirement_id=r["requirement_id"], lender_id=r["lender_id"], coverage_code=r["coverage_code"],
                coverage_type=r["coverage_type"], limit_basis=r["limit_basis"], operator=r["operator"],
                amount=Decimal(r["amount"]), currency=r["currency"], version=r["version"],
                effective_from=r["effective_from"], effective_to_exclusive=r["effective_to_exclusive"],
                citation=f"REQ:{r['requirement_id']}@{r['version']}",
            )
            for r in req["requirements"]
        ]
        state.facts["vip"] = vip
        state.facts["requirement_versions"] = req.get("requirement_versions")
        state.complete(Check.REQUIREMENTS_RETRIEVED)
        state.complete(Check.VIP_STATUS_RETRIEVED)

        # 7. Policy term gate ----------------------------------------------------------
        in_force, detail = policy_in_force(field_value(form22.fields, "policy_term"), state.review_date)
        if not in_force:
            state.add_issue("POLICY_NOT_IN_FORCE", "stop", f"{form22.document_id}: {detail}", [f"DOC:{form22.document_id}"])
            raise _StopReview(Outcome.STOP_DOCUMENT_REVIEW, "policy term not verified")
        state.complete(Check.POLICY_TERM_VERIFIED)

        # 8. Compare coverage (code as judge) + bounded ReAct for unknowns -------------
        state.results = [evaluate_requirement(r, state.evidence) for r in state.requirements]
        if any(r.status == "unknown" for r in state.results):
            self._evidence_loop(state)
        if len(state.results) == len(state.requirements):
            state.complete(Check.ALL_REQUIREMENTS_EVALUATED)

        # 9. Score and route ------------------------------------------------------------
        result = score(state.results, self.settings.partial_threshold)
        state.score = result.to_dict()
        is_vip = bool(vip.get("vip"))
        state.complete(Check.VIP_ROUTING_APPLIED)
        for r in state.results:
            if r.status == "unknown":
                state.add_issue("EVIDENCE_UNKNOWN", "review", f"{r.coverage_type}: {r.reason}", r.citations)
        category = result.category
        if category == "unresolved":
            return Outcome.EVIDENCE_UNRESOLVED, f"{result.unknown} requirement(s) without usable evidence"
        if category == "all_met":
            missing = missing_compliance_checks(state)
            if missing:  # trajectory guard: never recommend compliance without every check
                state.add_issue("TRAJECTORY_INCOMPLETE", "stop", f"Mandatory checks missing: {missing}")
                return Outcome.INCOMPLETE, "compliant recommendation blocked: mandatory checks missing"
            return (Outcome.COMPLIANT_VIP if is_vip else Outcome.COMPLIANT), "all requirements met"
        if category == "none_met":
            return Outcome.NON_COMPLIANT, "no requirements met"
        if category == "at_or_above_threshold":
            return Outcome.PARTIAL_WAIVER, f"{result.met}/{result.applicable} met (at or above threshold)"
        return Outcome.PARTIAL_BELOW_THRESHOLD, f"{result.met}/{result.applicable} met (below threshold)"

    # ------------------------------------------------------------------ bounded ReAct
    def _evidence_loop(self, state: ReviewState) -> None:
        planner = LLMPlanner(self.llm, self.settings, self.tracer) if self.llm else RulePlanner()
        observations: list[dict[str, Any]] = []
        requirement_by_id = {r.requirement_id: r for r in state.requirements}
        seen = {(e.document_id, e.page, e.row_index, e.raw_text) for e in state.evidence}
        stop_reason = "resolved"
        while True:
            unresolved = [
                {"coverage_code": r.coverage_code, "coverage_type": r.coverage_type,
                 "limit_basis": r.limit_basis, "reason": r.reason}
                for r in state.results if r.status == "unknown"
            ]
            if not unresolved:
                break
            if state.evidence_iterations >= self.settings.max_evidence_iterations:
                stop_reason = "iteration budget reached"
                break
            check_time_budget(state, self.settings)
            planned = planner.next_action(state, unresolved, observations)
            if planned.action == "finish":
                stop_reason = f"planner finished: {planned.purpose}"
                break
            state.evidence_iterations += 1
            arguments = {"loan_id": state.loan_id, **planned.arguments}
            try:
                result = self.tools.call(state, planned.action, arguments, purpose="evidence_loop")
            except GuardrailViolation as exc:
                observations.append({"action": planned.action, "error": f"denied: {exc}"})
                continue  # denial is logged; counts against the iteration budget
            except ToolError as exc:
                if exc.retryable:
                    raise
                observations.append({"action": planned.action, "error": str(exc)})
                continue
            new_evidence = self._evidence_from_observation(state, planned.action, result)
            added = []
            for e in new_evidence:
                key = (e.document_id, e.page, e.row_index, e.raw_text)
                if key not in seen:
                    seen.add(key)
                    state.evidence.append(e)
                    added.append(e.citation)
            observations.append(self._observation(planned, result, added))
            state.results = [
                evaluate_requirement(requirement_by_id[r.requirement_id], state.evidence) if r.status == "unknown" else r
                for r in state.results
            ]
        self.tracer.log(
            state.review_id, "evidence_loop_finished", iterations=state.evidence_iterations,
            planner=planner.name, stop_reason=stop_reason,
            unresolved=[r.requirement_id for r in state.results if r.status == "unknown"],
        )

    @staticmethod
    def _evidence_from_observation(state: ReviewState, action: str, result: dict[str, Any]) -> list[CoverageEvidence]:
        """Re-parse coverage values from tool output with code (never from model text)."""
        currency_by_doc = {d.document_id: field_value(d.fields, "currency") for d in state.documents}
        if action == "read_document":
            document_id = result["document_id"]
            currency = field_value(result.get("fields", {}), "currency") or currency_by_doc.get(document_id)
            return [replace_source(e, "search") for e in extract_coverage(document_id, result, currency)]
        evidence: list[CoverageEvidence] = []
        for hit in result.get("hits", []):
            row = hit.get("table_row")
            if row:
                evidence.extend(
                    replace_source(e, "search")
                    for e in extract_coverage(
                        hit["document_id"], {"coverage_rows": [row]}, currency_by_doc.get(hit["document_id"])
                    )
                )
        return evidence

    @staticmethod
    def _observation(planned: PlannedAction, result: dict[str, Any], added: list[str]) -> dict[str, Any]:
        if planned.action == "search_evidence":
            text = "\n".join(
                f"{h['document_id']} p{h['page']} l{h['line']}: "
                + (h["table_row"]["raw_text"] if h.get("table_row") else h["text"])
                for h in result.get("hits", [])[:8]
            )
            return {"action": planned.action, "arguments": planned.arguments, "hits": len(result.get("hits", [])),
                    "new_evidence": added, "text": text}
        rows = "\n".join(r["raw_text"] for r in result.get("coverage_rows", []))
        return {"action": planned.action, "arguments": planned.arguments, "document_id": result.get("document_id"),
                "new_evidence": added, "text": rows}

    # ------------------------------------------------------------------ finish
    def _finish(self, state: ReviewState, outcome: Outcome, reason: str) -> None:
        state.outcome = outcome
        state.stop_reason = reason
        state.route = ROUTES[outcome]
        state.summary = self._summary(state)
        build_drafts(state)
        if self.llm and outcome not in {Outcome.STOP_UNKNOWN_LOAN}:
            self._llm_explanation(state)
        state.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.tracer.log(
            state.review_id, "review_completed", outcome=outcome, stop_reason=reason, route=state.route,
            score=state.score or None, completed_checks=state.completed_checks,
            requirement_versions=state.facts.get("requirement_versions"),
            evidence_refs=sorted({c for r in state.results for c in r.citations}),
            drafts=[{"draft_id": d.draft_id, "kind": d.kind, "status": d.status} for d in state.drafts],
            tool_calls=state.tool_calls, evidence_iterations=state.evidence_iterations, llm_calls=state.llm_calls,
            duration_ms=round(state.elapsed_seconds() * 1000),
        )

    @staticmethod
    def _summary(state: ReviewState) -> str:
        outcome = state.outcome.value if state.outcome else "UNDETERMINED"
        head = f"{state.loan_id}: {outcome} - {state.stop_reason}."
        if state.score:
            head += f" {state.score['met']}/{state.score['applicable']} requirements met ({state.score['percent_met']}%)."
        problems = [r for r in state.results if r.status != "met"]
        lines = [head] + [f"- {r.coverage_type}: {r.reason}" for r in problems]
        stops = [i.message for i in state.issues if i.severity == "stop"]
        lines += [f"- {m}" for m in stops]
        lines.append(f"Next step: {state.route}")
        return "\n".join(lines)

    def _findings(self, state: ReviewState) -> dict[str, Any]:
        return {
            "loan_id": state.loan_id,
            "property": (state.facts.get("property") or {}).get("property_name"),
            "lender": (state.facts.get("lender") or {}).get("lender_name"),
            "outcome": state.outcome.value if state.outcome else None,
            "routing": state.route,
            "score": state.score or None,
            "score_text": (
                f"{state.score['met']} of {state.score['applicable']} requirements met "
                f"({state.score['percent_met']}% / {state.score['percent_met']:g}%); "
                f"threshold {state.score['threshold_percent']}% / {state.score['threshold_percent']:g}%"
                if state.score and state.score.get("percent_met") is not None
                else None
            ),
            "requirements": [
                {"coverage": r.coverage_type, "limit_basis": r.limit_basis, "status": r.status,
                 "required": f"{r.operator} {format_usd(r.required_amount)}",
                 "submitted": format_usd(r.evidence_amount), "reason": r.reason}
                for r in state.results
            ],
            "issues": [i.message for i in state.issues if i.severity in {"stop", "review"}],
        }

    def _llm_explanation(self, state: ReviewState) -> None:
        if state.llm_calls >= self.settings.max_llm_calls:
            return
        if self.llm is None:
            return
        findings = self._findings(state)
        state.llm_calls += 1
        try:
            reply = self.llm.complete_json(EXPLANATION_SYSTEM, explanation_user_message(findings), max_tokens=350)
        except LLMError as exc:
            self.tracer.log(state.review_id, "llm_error", purpose="explanation", error=str(exc))
            return
        text = str(reply.get("explanation", "")).strip()
        problems = validate_generated_text(text, json.dumps(findings))
        if problems:
            self.tracer.log(state.review_id, "llm_output_rejected", purpose="explanation", problems=problems)
            return
        state.facts["explanation"] = {"text": text, "generated_by": "llm-validated", "model": getattr(self.llm, "model", None)}


def replace_source(evidence: CoverageEvidence, source: str) -> CoverageEvidence:
    evidence.source = source
    return evidence


# ---------------------------------------------------------------------- reporting
def render_report(state: ReviewState) -> str:
    """Markdown assessment for the notebook/CLI."""
    out = [
        f"## Insurance review {state.review_id}: {state.loan_id}",
        f"**Outcome:** `{state.outcome.value if state.outcome else 'in progress'}`  ",
        f"**Next step:** {state.route}  ",
        f"**Reviewed by:** {state.actor.user_id} ({state.actor.role}) on {state.review_date} via `{state.tool_transport}` tools",
        "",
    ]
    prop, lender = state.facts.get("property") or {}, state.facts.get("lender") or {}
    if prop:
        out.append(f"Property: {prop.get('property_name')} ({prop.get('property_id')}); "
                   f"Lender: {lender.get('lender_name') or lender.get('lender_id') or 'n/a'}; "
                   f"VIP: {(state.facts.get('vip') or {}).get('vip', 'n/a')}")
    if state.score:
        s = state.score
        out.append(f"Score: {s['met']}/{s['applicable']} met ({s['percent_met']}%), threshold {s['threshold_percent']}%, "
                   f"{'final' if s['final'] else 'provisional (unknown evidence)'}")
    if state.results:
        out += ["", "| Requirement | Required | Submitted | Status | Evidence |", "|---|---|---|---|---|"]
        for r in state.results:
            out.append(
                f"| {r.coverage_type} ({r.limit_basis}) | {r.operator} {format_usd(r.required_amount)} | "
                f"{format_usd(r.evidence_amount)} | **{r.status}** | {', '.join(r.citations)} |"
            )
    issues = [i for i in state.issues if i.severity in {"stop", "review"}]
    if issues:
        out += ["", "**Issues for human review**"] + [f"- [{i.code}] {i.message}" for i in issues]
    if state.facts.get("explanation"):
        out += ["", f"**Explanation (LLM, validated against findings):** {state.facts['explanation']['text']}"]
    out += ["", "**Drafts (not sent - human review required)**"]
    for d in state.drafts:
        out.append(f"- `{d.draft_id}` {d.kind} -> {d.recipient}; sender: {d.sender_role}; "
                   f"needs: {', '.join(d.required_approvals)}; status: {d.status}")
    out += ["", f"Checks completed: {', '.join(state.completed_checks) or 'none'}",
            f"Tool calls: {state.tool_calls}; evidence iterations: {state.evidence_iterations}; LLM calls: {state.llm_calls}"]
    return "\n".join(out)
