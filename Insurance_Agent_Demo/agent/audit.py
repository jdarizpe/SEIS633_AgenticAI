"""Append-only execution trace (logs/execution_trace.jsonl).

One JSON object per event: review ID, timestamp, event, tool name, validated
arguments, outcome, evidence references, duration and stop reason. It records
observable actions only: never model reasoning, API keys or raw document text,
and e-mail addresses are redacted.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.state import jsonable

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SECRET_KEYS = {"api_key", "openai_api_key", "authorization", "password", "token", "secret"}
MAX_STRING = 300


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("***" if k.lower() in SECRET_KEYS else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        text = EMAIL_RE.sub("[email redacted]", value)
        return text if len(text) <= MAX_STRING else text[:MAX_STRING] + "…"
    return value


def summarise_tool_result(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Small, non-sensitive summary of a tool result for the trace (no document text)."""
    if name == "read_document":
        return {
            "document_id": result.get("document_id"),
            "pages_read": result.get("pages_read"),
            "coverage_rows": len(result.get("coverage_rows", [])),
            "fields": sorted(result.get("fields", {})),
        }
    if name == "search_evidence":
        return {"hits": [f"DOC:{h['document_id']}#p{h['page']}:l{h['line']}" for h in result.get("hits", [])]}
    if name == "get_insurance_documents":
        return {"documents": [d["document_id"] for d in result.get("documents", [])]}
    if name == "get_lender_requirements":
        return {
            "requirements": [r["requirement_id"] for r in result.get("requirements", [])],
            "versions": result.get("requirement_versions"),
        }
    if name == "get_loan_property":
        loan, prop = result.get("loan") or {}, result.get("property") or {}
        return {
            "found": result.get("found"),
            "loan_status": loan.get("status"),
            "loan_good_standing": loan.get("good_standing"),
            "property_id": prop.get("property_id"),
            "property_status": prop.get("status"),
            "property_good_standing": prop.get("good_standing"),
        }
    if name == "get_assigned_lender":
        lender = result.get("lender") or {}
        return {"found": result.get("found"), "lender_id": result.get("lender_id"), "lender_status": lender.get("status")}
    if name == "get_lender_vip_status":
        return {k: result.get(k) for k in ("found", "vip", "validation_count", "manager_confirmation")}
    return {"keys": sorted(result)}


class TraceLogger:
    """Thread-safe JSONL writer. Pass ``path=None`` to keep events in memory only."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, review_id: str, event: str, **fields: Any) -> dict[str, Any]:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "review_id": review_id,
            "event": event,
            **redact(jsonable(fields)),
        }
        with self._lock:
            self.events.append(record)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def for_review(self, review_id: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["review_id"] == review_id]
