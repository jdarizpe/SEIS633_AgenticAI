"""Command-line entry point.

    python -m agent.cli LN-1001 "Oakwood Apartments" --user analyst.1 --role analyst
    python -m agent.cli LN-1001 "Oakwood Apartments" --transport direct --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python agent/cli.py ...` from any folder
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.config import ConfigError, load_settings
from agent.orchestrator import InsuranceComplianceAgent, render_report
from agent.state import Actor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one insurance compliance review.")
    parser.add_argument("loan_id")
    parser.add_argument("property_name")
    parser.add_argument("--user", default="analyst.demo")
    parser.add_argument("--role", default="analyst", choices=["analyst", "manager"])
    parser.add_argument("--transport", choices=["mcp", "direct"])
    parser.add_argument("--json", action="store_true", help="print the full review state as JSON")
    args = parser.parse_args(argv)
    try:
        overrides = {"tool_transport": args.transport} if args.transport else {}
        settings = load_settings(**overrides)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    with InsuranceComplianceAgent.from_settings(settings) as agent:
        state = agent.run_review(args.loan_id, args.property_name, Actor(args.user, args.role))
    if args.json:
        print(json.dumps(state.to_dict(), indent=2))
    else:
        print(render_report(state))
        for draft in state.drafts:
            print(f"\n--- {draft.draft_id} {draft.kind} to {draft.recipient}\nSubject: {draft.subject}\n{draft.body}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
