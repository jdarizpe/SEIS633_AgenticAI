"""Shared validation helpers for the tool servers.

Every tool validates its own inputs (defence in depth): the agent-side
guardrails validate first, and the servers reject anything malformed again.
"""

from __future__ import annotations

import re
from datetime import date

LOAN_ID_RE = re.compile(r"^LN-\d{4}$")
LENDER_ID_RE = re.compile(r"^L-\d{3}$")
DOCUMENT_ID_RE = re.compile(r"^LN-\d{4}/[A-Za-z0-9_\-]{1,64}\.pdf$")


class ToolInputError(ValueError):
    """The caller supplied invalid arguments (not retried)."""


class DataContractError(RuntimeError):
    """Source data violates the agreed data contract (not retried; escalate)."""


def require_loan_id(value: object) -> str:
    if not isinstance(value, str) or not LOAN_ID_RE.fullmatch(value.strip()):
        raise ToolInputError(f"loan_id must match LN-#### (got {value!r})")
    return value.strip()


def require_lender_id(value: object) -> str:
    if not isinstance(value, str) or not LENDER_ID_RE.fullmatch(value.strip()):
        raise ToolInputError(f"lender_id must match L-### (got {value!r})")
    return value.strip()


def require_iso_date(value: object, name: str = "as_of_date") -> date:
    if not isinstance(value, str):
        raise ToolInputError(f"{name} must be an ISO date string")
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ToolInputError(f"{name} must be YYYY-MM-DD (got {value!r})") from exc


def clean(value: object) -> str | None:
    """Normalise a spreadsheet cell to a stripped string or None (never imputes)."""
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "nat", "<na>"}:
        return None
    return text


def yes_no(value: object, field: str) -> bool:
    text = (clean(value) or "").lower()
    if text in {"yes", "y", "true"}:
        return True
    if text in {"no", "n", "false"}:
        return False
    raise DataContractError(f"{field} must be Yes/No (got {value!r})")


def mcp_error_codes(func):
    """Return expected failures as a structured ``{"error": {...}}`` payload.

    The MCP SDK hides exception messages from clients, so known failure types
    are returned as data with a stable code the client maps back to an exception.
    """
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ToolInputError as exc:
            return {"error": {"code": "INVALID_ARGUMENT", "message": str(exc)}}
        except DataContractError as exc:
            return {"error": {"code": "DATA_CONTRACT_ERROR", "message": str(exc)}}

    return wrapper
