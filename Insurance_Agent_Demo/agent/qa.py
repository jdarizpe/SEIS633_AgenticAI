"""Grounded Q&A about one completed review (retrieval-augmented, case-scoped).

Retrieval is exact and case-scoped: snippets come only from the review's own
LMS facts, requirement results and document evidence (no cross-case search and
no vector store, which the folder guide says is not needed for short forms).
With an LLM, answers must cite snippet IDs and pass figure/ID validation;
otherwise a deterministic answer lists the best-matching evidence.
Conversation history is bounded and lives only for the review session.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from agent.audit import TraceLogger
from agent.compliance_engine import format_usd
from agent.extraction import COVERAGE_TAXONOMY
from agent.guardrails import authorize, validate_actor, validate_generated_text
from agent.llm import LLMClient, LLMError
from agent.prompts import QA_SYSTEM, qa_user_message
from agent.state import Actor, ReviewState

MAX_HISTORY = 6
TOP_K = 6
STOPWORDS = {"the", "a", "an", "is", "are", "of", "for", "to", "and", "or", "in", "on", "what", "why", "how",
             "does", "do", "was", "it", "this", "that", "with", "my", "our", "loan", "review"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS}


def build_snippets(state: ReviewState) -> list[tuple[str, str]]:
    """(citation, text) pairs describing everything the review established."""
    snippets: list[tuple[str, str]] = [
        ("REVIEW", f"Outcome {state.outcome.value if state.outcome else 'n/a'}: {state.stop_reason}. Next step: {state.route}"),
    ]
    if state.score:
        s = state.score
        snippets.append(("REVIEW:score", f"{s['met']} of {s['applicable']} requirements met ({s['percent_met']}%); "
                                         f"threshold {s['threshold_percent']}%; final={s['final']}"))
    loan, prop, lender, vip = (state.facts.get(k) or {} for k in ("loan", "property", "lender", "vip"))
    if loan:
        snippets.append((loan.get("citation", "LMS"), f"Loan {state.loan_id} status {loan.get('status')}, good standing {loan.get('good_standing')}"))
    if prop:
        snippets.append((prop.get("citation", "LMS"), f"Property {prop.get('property_name')} ({prop.get('property_id')}) status {prop.get('status')}, good standing {prop.get('good_standing')}"))
    if lender:
        snippets.append((lender.get("citation", "LMS"), f"Lender {lender.get('lender_name')} ({lender.get('lender_id')}) status {lender.get('status')}"))
    if vip:
        snippets.append((vip.get("citation", "RequirementsDB"), f"Lender VIP {vip.get('vip')}; validations required {vip.get('validation_count')}; manager confirmation {vip.get('manager_confirmation')}"))
    for r in state.results:
        names = " ".join(COVERAGE_TAXONOMY.get(r.coverage_code, ()))
        snippets.append((r.citations[0], f"Requirement {r.requirement_id} {r.coverage_type} ({names}) {r.limit_basis} "
                                         f"{r.operator} {format_usd(r.required_amount)}: {r.status} - {r.reason}"))
    for e in state.evidence:
        snippets.append((e.citation, f"{e.coverage_type} | {e.limit_basis} | {e.amount_text}"))
    for i in state.issues:
        snippets.append((i.citations[0] if i.citations else f"ISSUE:{i.code}", f"Issue {i.code} ({i.severity}): {i.message}"))
    return snippets


@dataclass
class ReviewConversation:
    """Bounded Q&A session over one review."""

    state: ReviewState
    llm: LLMClient | None = None
    tracer: TraceLogger | None = None
    history: list[dict[str, str]] = field(default_factory=list)

    def ask(self, question: str, actor: Actor) -> dict:
        validate_actor(actor)
        authorize(actor, "ask")
        question = (question or "").strip()[:500]
        if not question:
            return {"answer": "Please ask a question about this review.", "citations": [], "supported": False}
        snippets = build_snippets(self.state)
        q_tokens = _tokens(question)
        ranked = sorted(snippets, key=lambda s: len(q_tokens & _tokens(s[1] + " " + s[0])), reverse=True)
        top = [s for s in ranked[:TOP_K] if q_tokens & _tokens(s[1] + " " + s[0])] or ranked[:2]
        numbered = [(f"E{i}", cite, text) for i, (cite, text) in enumerate(top, start=1)]
        response = self._llm_answer(question, numbered) if self.llm else None
        if response is None:
            response = {
                "answer": "Relevant evidence from this review:\n" + "\n".join(f"- {t} [{sid}]" for sid, _, t in numbered),
                "citations": [sid for sid, _, _ in numbered],
                "supported": True,
                "generated_by": "retrieval-only",
            }
        response["sources"] = {sid: cite for sid, cite, _ in numbered}
        self.history = (self.history + [{"question": question, "answer": response["answer"]}])[-MAX_HISTORY:]
        if self.tracer:
            self.tracer.log(self.state.review_id, "qa_answer", actor=actor.user_id, citations=response["citations"],
                            supported=response["supported"], generated_by=response.get("generated_by"))
        return response

    def _llm_answer(self, question: str, numbered: list[tuple[str, str, str]]) -> dict | None:
        if self.llm is None:
            return None
        try:
            reply = self.llm.complete_json(QA_SYSTEM, qa_user_message(question, numbered, self.history), max_tokens=400)
        except LLMError:
            return None
        answer = str(reply.get("answer", "")).strip()
        citations = [c for c in reply.get("citations", []) if isinstance(c, str)]
        valid_ids = {sid for sid, _, _ in numbered}
        allowed = json.dumps([text for _, _, text in numbered])
        problems = validate_generated_text(answer, allowed)
        if not set(citations) <= valid_ids or set(re.findall(r"\[(E\d+)\]", answer)) - valid_ids:
            problems.append("citation to evidence that was not provided")
        if problems:
            if self.tracer:
                self.tracer.log(self.state.review_id, "llm_output_rejected", purpose="qa", problems=problems)
            return None
        return {"answer": answer, "citations": citations, "supported": bool(reply.get("supported")),
                "generated_by": "llm-validated"}
