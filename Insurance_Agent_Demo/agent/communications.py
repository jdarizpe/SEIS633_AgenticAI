"""Unsent communication drafts for each Visio branch (autonomy tier A1: draft only).

Drafts are built from validated findings with fixed templates, so every figure
in them comes from the rule engine and the cited sources. Each draft states who
must review it and who sends it manually; the agent cannot send anything.
"""

from __future__ import annotations

from agent.compliance_engine import format_usd
from agent.state import Draft, Outcome, ReviewState

DISCLAIMER = (
    "[DRAFT prepared by the Insurance Compliance Agent for human review. Not sent. "
    "Verify against the cited sources before use.]"
)


def _ctx(state: ReviewState) -> dict[str, str]:
    borrower = state.facts.get("borrower") or {}
    prop = state.facts.get("property") or {}
    lender = state.facts.get("lender") or {}
    return {
        "loan": state.loan_id,
        "borrower": borrower.get("borrower_name") or "the borrower",
        "borrower_email": borrower.get("contact_email") or "borrower contact not on file",
        "property": prop.get("property_name") or state.submitted_property_name,
        "lender": lender.get("lender_name") or "the assigned lender",
        "lender_id": lender.get("lender_id") or "none assigned",
        "lender_recipient": f"{lender.get('lender_name') or 'Assigned lender'} (contact address not held in LMS)",
    }


def _requirement_lines(state: ReviewState, statuses: set[str] | None = None) -> str:
    lines = []
    for r in state.results:
        if statuses and r.status not in statuses:
            continue
        evidence = format_usd(r.evidence_amount) if r.evidence_amount is not None else "not established"
        lines.append(
            f"  - {r.coverage_type} ({r.limit_basis}): required {r.operator} {format_usd(r.required_amount)}; "
            f"submitted {evidence} -> {r.status.replace('_', ' ').upper()}"
        )
    return "\n".join(lines) or "  - (no requirement results)"


def _issue_lines(state: ReviewState) -> str:
    relevant = [i for i in state.issues if i.severity in {"stop", "review"}]
    return "\n".join(f"  - {i.message}" for i in relevant) or "  - (none recorded)"


def _score_line(state: ReviewState) -> str:
    s = state.score
    if not s:
        return ""
    return f"{s['met']} of {s['applicable']} requirements met ({s['percent_met']}%)."


def _draft(state: ReviewState, kind: str, audience: str, recipient: str, subject: str, body: str,
           sender_role: str, approvals: list[str]) -> Draft:
    citations = sorted({c for r in state.results for c in r.citations} | {c for i in state.issues for c in i.citations})
    return Draft(
        draft_id=f"{state.review_id}-{len(state.drafts) + 1:02d}",
        kind=kind,
        audience=audience,
        recipient=recipient,
        subject=subject,
        body=f"{DISCLAIMER}\n\n{body.strip()}\n",
        sender_role=sender_role,
        required_approvals=approvals,
        citations=citations,
    )


def build_drafts(state: ReviewState) -> list[Draft]:
    """Create the drafts that the outcome's Visio branch calls for."""
    c = _ctx(state)
    o = state.outcome
    drafts: list[Draft] = []

    def add(*args, **kwargs) -> None:
        draft = _draft(state, *args, **kwargs)
        state.drafts.append(draft)
        drafts.append(draft)

    if o in {Outcome.STOP_UNKNOWN_LOAN, Outcome.STOP_LOAN_NOT_ELIGIBLE, Outcome.STOP_PROPERTY_MISMATCH}:
        add("MANAGER_ESCALATION_LOAN", "manager", "Insurance Manager",
            f"Insurance review stopped - {c['loan']} not eligible for review",
            f"""Hello,

The quarterly insurance submission for loan {c['loan']} (property submitted as "{state.submitted_property_name}")
could not proceed because the loan or property is not active and in good standing, or could not be
matched in the Loan Management System:
{_issue_lines(state)}

Please advise on next steps.

Insurance Analyst""", "analyst", ["approve_draft"])

    elif o == Outcome.STOP_FORMS_INCONSISTENT:
        add("BORROWER_RESUBMISSION", "borrower", c["borrower_email"],
            f"Insurance documents for loan {c['loan']} - discrepancy, please resubmit",
            f"""Dear {c['borrower']},

Thank you for your quarterly insurance submission for {c['property']} (loan {c['loan']}).
The Form 22 and Form 11 you provided do not agree on the following item(s):
{_issue_lines(state)}

Please correct the documents so that both forms are consistent and resubmit them.

Insurance Analyst""", "analyst", ["approve_draft"])

    elif o in {Outcome.STOP_LENDER_MISSING, Outcome.STOP_LENDER_INACTIVE}:
        reason = "does not have a lender assigned" if o == Outcome.STOP_LENDER_MISSING else "has a lender that is not active"
        add("MANAGER_ESCALATION_LENDER", "manager", "Insurance Manager",
            f"Escalation - lender issue on loan {c['loan']}",
            f"""Hello,

Borrower {c['borrower']} for loan {c['loan']} and property {c['property']} {reason}
(lender on file: {c['lender_id']}). The insurance review request needs to be escalated.
{_issue_lines(state)}

Insurance Analyst""", "analyst", ["approve_draft"])

    elif o == Outcome.COMPLIANT:
        add("LENDER_COMPLIANCE_CONFIRMATION", "lender", c["lender_recipient"],
            f"Insurance compliance confirmation - {c['property']} (loan {c['loan']})",
            f"""Dear {c['lender']},

Following our quarterly insurance review, the property {c['property']} (loan {c['loan']}) is compliant
with your insurance requirements:
{_requirement_lines(state)}

Insurance Analyst""", "analyst", ["approve_draft"])

    elif o == Outcome.COMPLIANT_VIP:
        validations = int((state.facts.get("vip") or {}).get("validation_count") or 2)
        add("MANAGER_NOTIFICATION_VIP", "manager", "Insurance Manager",
            f"VIP lender review - borrower compliant on loan {c['loan']}",
            f"""Hello,

{c['lender']} is a VIP lender. After {validations} analyst validation(s) of the requirements, borrower
{c['borrower']} (loan {c['loan']}, property {c['property']}) is compliant:
{_requirement_lines(state)}

Please review and send the lender confirmation.

Insurance Analyst""", "analyst", ["vip_validations", "approve_draft"])
        add("LENDER_COMPLIANCE_CONFIRMATION_VIP", "lender", c["lender_recipient"],
            f"Insurance compliance confirmation - {c['property']} (loan {c['loan']})",
            f"""Dear {c['lender']},

We confirm that the property {c['property']} (loan {c['loan']}) is compliant with your insurance
requirements following our quarterly review:
{_requirement_lines(state)}

Insurance Manager""", "manager", ["manager_confirmation"])

    elif o == Outcome.PARTIAL_WAIVER:
        add("MANAGER_ESCALATION_PARTIAL", "manager", "Insurance Manager",
            f"Escalation - partial insurance compliance on loan {c['loan']}",
            f"""Hello,

The insurance submission for loan {c['loan']} ({c['property']}, lender {c['lender']}) is partially compliant.
{_score_line(state)}
{_requirement_lines(state)}

I plan to ask the borrower for an explanation or a waiver request for the lender. Please review.

Insurance Analyst""", "analyst", ["approve_draft"])
        add("BORROWER_EXPLANATION_WAIVER_REQUEST", "borrower", c["borrower_email"],
            f"Insurance requirements not fully met - loan {c['loan']}",
            f"""Dear {c['borrower']},

Our quarterly review of the insurance for {c['property']} (loan {c['loan']}) found that the following
requirement(s) are not met:
{_requirement_lines(state, {'not_met'})}

Please provide an explanation, or a waiver request for the lender's consideration.

Insurance Analyst""", "analyst", ["resolve_escalation"])

    elif o == Outcome.NON_COMPLIANT:
        add("MANAGER_ESCALATION_NONCOMPLIANT", "manager", "Insurance Manager",
            f"Escalation - property not compliant on loan {c['loan']}",
            f"""Hello,

No insurance requirements are met for loan {c['loan']} ({c['property']}, lender {c['lender']}).
{_score_line(state)}
{_requirement_lines(state)}

I plan to notify the borrower that the property is not compliant. Please review.

Insurance Analyst""", "analyst", ["approve_draft"])
        add("BORROWER_NONCOMPLIANCE_NOTICE", "borrower", c["borrower_email"],
            f"Property not compliant with insurance requirements - loan {c['loan']}",
            f"""Dear {c['borrower']},

Our quarterly review found that the insurance for {c['property']} (loan {c['loan']}) is not compliant
with the lender's requirements:
{_requirement_lines(state)}

Please contact us to discuss how the coverage will be brought into compliance.

Insurance Analyst""", "analyst", ["resolve_escalation"])

    else:  # below threshold, unresolved evidence, document/requirement problems, incomplete
        add("MANAGER_REVIEW_REQUEST", "manager", "Insurance Manager",
            f"Human review required - insurance review for loan {c['loan']}",
            f"""Hello,

The insurance review for loan {c['loan']} ({c['property']}) needs a human decision.
Outcome: {o.value if o else 'not determined'} - {state.route}
{_score_line(state)}
Requirement results:
{_requirement_lines(state)}
Open issues:
{_issue_lines(state)}

No borrower or lender communication has been drafted because the approved workflow does not define
this case. Please decide how to proceed.

Insurance Analyst""", "analyst", ["approve_draft"])
    return drafts
