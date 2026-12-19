"""Insurance Compliance Agent.

Convenience imports (resolved lazily so tool-server subprocesses stay light)::

    from agent import Actor, InsuranceComplianceAgent, load_settings, render_report
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "Actor",
    "InsuranceComplianceAgent",
    "Outcome",
    "ReviewConversation",
    "load_settings",
    "render_report",
]

_EXPORTS = {
    "Actor": "agent.state",
    "Outcome": "agent.state",
    "InsuranceComplianceAgent": "agent.orchestrator",
    "render_report": "agent.orchestrator",
    "ReviewConversation": "agent.qa",
    "load_settings": "agent.config",
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'agent' has no attribute {name!r}")
