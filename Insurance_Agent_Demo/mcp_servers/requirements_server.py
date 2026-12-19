"""Lender Requirements tool server: get_lender_requirements and get_lender_vip_status.

Implements the data contract from the capstone: a versioned list of
requirements (ID, normalised coverage code/type, limit basis, operator, amount,
currency, effective window, version) filtered by lender, Required flag and
as-of date. Contract violations (unsupported operator, missing mandatory
fields, overlapping versions for one coverage) are rejected, never guessed.

Run as an MCP server over stdio:  python -m mcp_servers.requirements_server
"""

from __future__ import annotations

import os
import sys
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_servers.common import (
    mcp_error_codes,
    DataContractError,
    clean,
    require_iso_date,
    require_lender_id,
    yes_no,
)

SUPPORTED_OPERATORS = {">=", ">", "<=", "<", "=="}
MANDATORY_FIELDS = (
    "Requirement ID",
    "Lender ID",
    "Coverage Code",
    "Coverage Type",
    "Limit Basis",
    "Operator",
    "Amount",
    "Currency",
    "Required",
    "Effective From",
    "Effective To (exclusive)",
    "Version",
)
SOURCE_SYSTEM = "RequirementsDB"


class RequirementsRepository:
    """Read-only access to the synthetic Lender Requirements workbook."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        frames = pd.read_excel(self.path, sheet_name=["Lenders", "Requirements"], dtype=str)
        self._lenders: dict[str, dict[str, Any]] = {}
        for row_number, record in enumerate(frames["Lenders"].to_dict(orient="records"), start=2):
            row: dict[str, Any] = {k: clean(v) for k, v in record.items()}
            if row.get("Lender ID"):
                row["_row"] = row_number
                self._lenders[row["Lender ID"]] = row
        self._requirements: list[dict[str, Any]] = []
        for row_number, record in enumerate(frames["Requirements"].to_dict(orient="records"), start=2):
            row = {k: clean(v) for k, v in record.items()}
            if any(v is not None for v in row.values()):
                row["_row"] = row_number
                self._requirements.append(row)

    @staticmethod
    def _parse_requirement(row: dict[str, Any]) -> dict[str, Any]:
        missing = [name for name in MANDATORY_FIELDS if row.get(name) is None]
        if missing:
            raise DataContractError(f"Requirement row {row['_row']} missing mandatory fields: {missing}")
        operator = row["Operator"]
        if operator not in SUPPORTED_OPERATORS:
            raise DataContractError(f"Requirement {row['Requirement ID']} has unsupported operator {operator!r}")
        try:
            amount = Decimal(row["Amount"])
        except InvalidOperation as exc:
            raise DataContractError(f"Requirement {row['Requirement ID']} amount is not numeric") from exc
        if amount < 0:
            raise DataContractError(f"Requirement {row['Requirement ID']} amount is negative")
        try:
            start = date.fromisoformat(row["Effective From"][:10])
            end = date.fromisoformat(row["Effective To (exclusive)"][:10])
        except ValueError as exc:
            raise DataContractError(f"Requirement {row['Requirement ID']} has invalid effective dates") from exc
        if end <= start:
            raise DataContractError(f"Requirement {row['Requirement ID']} effective window is empty")
        return {
            "requirement_id": row["Requirement ID"],
            "lender_id": row["Lender ID"],
            "coverage_code": row["Coverage Code"].upper(),
            "coverage_type": row["Coverage Type"],
            "limit_basis": row["Limit Basis"],
            "operator": operator,
            "amount": str(int(amount)) if amount == amount.to_integral_value() else str(amount),
            "currency": row["Currency"].upper(),
            "required": yes_no(row["Required"], "Requirements.Required"),
            "effective_from": start.isoformat(),
            "effective_to_exclusive": end.isoformat(),
            "version": row["Version"],
            "citation": f"RequirementsDB:Requirements!row{row['_row']}",
        }

    def get_lender_requirements(self, lender_id: str, as_of_date: str) -> dict[str, Any]:
        """Required, in-effect coverage requirements for one lender on ``as_of_date``."""
        lender_id = require_lender_id(lender_id)
        as_of = require_iso_date(as_of_date)
        applicable: list[dict[str, Any]] = []
        for row in self._requirements:
            if row.get("Lender ID") != lender_id:
                continue
            requirement = self._parse_requirement(row)
            in_window = requirement["effective_from"] <= as_of.isoformat() < requirement["effective_to_exclusive"]
            if requirement["required"] and in_window:
                applicable.append(requirement)
        codes = [r["coverage_code"] for r in applicable]
        duplicates = sorted({c for c in codes if codes.count(c) > 1})
        if duplicates:
            raise DataContractError(
                f"Conflicting requirement versions for lender {lender_id} on {as_of}: {duplicates}"
            )
        lender = self._lenders.get(lender_id)
        return {
            "lender_id": lender_id,
            "as_of_date": as_of.isoformat(),
            "lender_known": lender is not None,
            "lender_status_in_requirements_db": lender.get("Status") if lender else None,
            "requirements": sorted(applicable, key=lambda r: r["requirement_id"]),
            "requirement_versions": sorted({r["version"] for r in applicable}),
            "source": {"system": SOURCE_SYSTEM, "sheet": "Requirements"},
        }

    def get_lender_vip_status(self, lender_id: str) -> dict[str, Any]:
        """VIP flag and approval routing (validation count, manager confirmation)."""
        lender_id = require_lender_id(lender_id)
        lender = self._lenders.get(lender_id)
        if lender is None:
            return {"lender_id": lender_id, "found": False, "source": {"system": SOURCE_SYSTEM, "sheet": "Lenders"}}
        try:
            validation_count = int(lender.get("Validation Count") or "")
        except ValueError as exc:
            raise DataContractError(f"Lender {lender_id} Validation Count is not an integer") from exc
        return {
            "lender_id": lender_id,
            "found": True,
            "lender_name": lender.get("Lender Name"),
            "status_in_requirements_db": lender.get("Status"),
            "vip": yes_no(lender.get("VIP"), "Lenders.VIP"),
            "validation_count": validation_count,
            "manager_confirmation": yes_no(lender.get("Manager Confirmation"), "Lenders.Manager Confirmation"),
            "citation": f"RequirementsDB:Lenders!row{lender['_row']}",
            "source": {"system": SOURCE_SYSTEM, "sheet": "Lenders"},
        }


def build_server(repository: RequirementsRepository):
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP as MCPServer

    server = MCPServer("requirements_server", instructions="Read-only, versioned lender coverage requirements.")

    @server.tool()
    @mcp_error_codes
    def get_lender_requirements(lender_id: str, as_of_date: str) -> dict:
        """Return required, in-effect coverage requirements for an exact Lender ID on an ISO as-of date."""
        return repository.get_lender_requirements(lender_id, as_of_date)

    @server.tool()
    @mcp_error_codes
    def get_lender_vip_status(lender_id: str) -> dict:
        """Return the VIP flag and approval routing (validation count, manager confirmation) for a lender."""
        return repository.get_lender_vip_status(lender_id)

    return server


def main() -> None:
    path = os.environ.get("REQUIREMENTS_PATH") or str(
        Path(__file__).resolve().parent.parent / "data" / "Requirements.xlsx"
    )
    build_server(RequirementsRepository(path)).run()


if __name__ == "__main__":
    main()
