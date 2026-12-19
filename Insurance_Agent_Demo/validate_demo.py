"""Run from any directory: python /path/to/Insurance_Agent_Demo/validate_demo.py"""
from pathlib import Path
from demo_support import (start_agent, golden_evaluation, adversarial_evaluation,
                          vip_demo, show_review, trace_for)
from agent import Actor, ReviewConversation
from agent.prompts import PLANNER_SYSTEM, EXPLANATION_SYSTEM, QA_SYSTEM

class ScriptedModel:
    """Explicit test double: exercises model-driven control flow without an API."""
    model = "scripted-test-double"
    def __init__(self):
        self.plans = 0
    def complete_json(self, system, user, *, max_tokens=600):
        if system == PLANNER_SYSTEM:
            self.plans += 1
            if self.plans == 1:
                return {"action": "search_evidence", "arguments": {"query": "umbrella liability"},
                        "target_coverage_code": "UL", "purpose": "Test evidence lookup"}
            return {"action": "finish", "arguments": {}, "purpose": "Evidence still missing"}
        if system == EXPLANATION_SYSTEM:
            return {"explanation": "Umbrella liability coverage is not established; human review is required."}
        if system == QA_SYSTEM:
            return {"answer": "Refer to the review evidence [E1].", "citations": ["E1"], "supported": True}
        raise AssertionError("Unexpected prompt")

def main():
    root = Path(__file__).resolve().parent
    with start_agent(root, transport="mcp") as agent:
        golden = golden_evaluation(agent)
        print(golden.to_string(index=False))
        assert golden["Pass"].all(), "Golden tests failed"
        safety = adversarial_evaluation(agent)
        print(safety.to_string(index=False))
        assert safety["Pass"].all(), "Adversarial tests failed"
        vip, denied = vip_demo(agent)
        assert denied and all(d.status == "APPROVED_FOR_MANUAL_SEND" for d in vip.drafts)
        state = agent.run_review("LN-1013", "Summit Apartments", Actor("analyst.1", "analyst"))
        assert state.score["percent_met"] == 80 and not state.score["final"]
        assert state.llm_calls == 0 and state.evidence_iterations >= 1
        reply = ReviewConversation(state, llm=agent.llm, tracer=agent.tracer).ask("Why is umbrella liability unknown?", Actor("analyst.1", "analyst"))
        assert reply["citations"] and "umbrella" in reply["answer"].lower()
        assert not trace_for(agent, state).empty
        show_review(state)
        agent.llm = ScriptedModel()
        planned = agent.run_review("LN-1013", "Summit Apartments", Actor("analyst.1", "analyst"))
        assert planned.outcome.value == "EVIDENCE_UNRESOLVED" and planned.evidence_iterations == 1
        assert planned.llm_calls >= 3 and planned.facts["explanation"]["generated_by"] == "llm-validated"
        events = agent.tracer.for_review(planned.review_id)
        assert any(e["event"] == "llm_planner_action" and e["action"] == "search_evidence" for e in events)
        print("PASS: scripted model selected a genuine MCP evidence search and retained human escalation (not a live API test).")
        print("PASS: 15/15 golden, 2/2 adversarial, VIP gate, evidence loop, follow-up, report, trace.")
if __name__ == "__main__":
    main()
