"""LMS tool server: get_loan_property and get_assigned_lender.

Reads only the approved sheets of LMS.xlsx (Loans, Properties, Borrowers,
Lenders). The "Test Cases" and "README" sheets are developer-only and are never
loaded. Replace :class:`LMSRepository` with an LMS API/database adapter later;
the tool contracts stay the same.

Run as an MCP server over stdio:  python -m mcp_servers.lms_server
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in (None, ""):  # allow `python mcp_servers/lms_server.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_servers.common import mcp_error_codes, DataContractError, clean, require_loan_id, yes_no

APPROVED_SHEETS = ("Loans", "Properties", "Borrowers", "Lenders")
SOURCE_SYSTEM = "LMS"


class LMSRepository:
    """Read-only, exact-key access to the synthetic LMS workbook."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        frames = pd.read_excel(self.path, sheet_name=list(APPROVED_SHEETS), dtype=str)
        self._loans = self._index(frames["Loans"], "Loan ID")
        self._properties = self._index(frames["Properties"], "Property ID")
        self._borrowers = self._index(frames["Borrowers"], "Borrower ID")
        self._lenders = self._index(frames["Lenders"], "Lender ID")

    @staticmethod
    def _index(frame: pd.DataFrame, key: str) -> dict[str, dict[str, Any]]:
        if key not in frame.columns:
            raise DataContractError(f"LMS sheet is missing key column {key!r}")
        index: dict[str, dict[str, Any]] = {}
        for row_number, record in enumerate(frame.to_dict(orient="records"), start=2):
            row: dict[str, Any] = {col: clean(val) for col, val in record.items()}
            identifier = row.get(key)
            if identifier is None:
                continue
            if identifier in index:
                raise DataContractError(f"Duplicate {key} {identifier!r} in LMS")
            row["_row"] = row_number  # spreadsheet row, for citations
            index[identifier] = row
        return index

    def get_loan_property(self, loan_id: str) -> dict[str, Any]:
        """Loan standing, property identity/standing and borrower for one loan."""
        loan_id = require_loan_id(loan_id)
        loan = self._loans.get(loan_id)
        if loan is None:
            return {"found": False, "loan_id": loan_id, "source": {"system": SOURCE_SYSTEM, "sheet": "Loans"}}
        prop = self._properties.get(loan.get("Property ID") or "")
        borrower = self._borrowers.get(loan.get("Borrower ID") or "")
        return {
            "found": True,
            "loan_id": loan_id,
            "loan": {
                "loan_id": loan_id,
                "property_id": loan.get("Property ID"),
                "borrower_id": loan.get("Borrower ID"),
                "status": loan.get("Status"),
                "good_standing": yes_no(loan.get("Good Standing"), "Loans.Good Standing"),
                "citation": f"LMS:Loans!row{loan['_row']}",
            },
            "property": None
            if prop is None
            else {
                "property_id": prop.get("Property ID"),
                "property_name": prop.get("Property Name"),
                "property_type": prop.get("Property Type"),
                "city": prop.get("City"),
                "state": prop.get("State"),
                "county": prop.get("County"),
                "status": prop.get("Status"),
                "good_standing": yes_no(prop.get("Good Standing"), "Properties.Good Standing"),
                "citation": f"LMS:Properties!row{prop['_row']}",
            },
            "borrower": None
            if borrower is None
            else {
                "borrower_id": borrower.get("Borrower ID"),
                "borrower_name": borrower.get("Borrower Name"),
                "contact_email": borrower.get("Contact Email"),
                "citation": f"LMS:Borrowers!row{borrower['_row']}",
            },
            "source": {"system": SOURCE_SYSTEM, "sheets": ["Loans", "Properties", "Borrowers"]},
        }

    def get_assigned_lender(self, loan_id: str) -> dict[str, Any]:
        """Assigned lender ID and LMS lender status. A blank lender is never imputed."""
        loan_id = require_loan_id(loan_id)
        loan = self._loans.get(loan_id)
        if loan is None:
            return {"found": False, "loan_id": loan_id, "source": {"system": SOURCE_SYSTEM, "sheet": "Loans"}}
        lender_id = loan.get("Lender ID")
        lender = self._lenders.get(lender_id) if lender_id else None
        return {
            "found": True,
            "loan_id": loan_id,
            "lender_id": lender_id,
            "lender": None
            if lender is None
            else {
                "lender_id": lender_id,
                "lender_name": lender.get("Lender Name"),
                "status": lender.get("Status"),
                "citation": f"LMS:Lenders!row{lender['_row']}",
            },
            "loan_citation": f"LMS:Loans!row{loan['_row']}",
            "source": {"system": SOURCE_SYSTEM, "sheets": ["Loans", "Lenders"]},
        }


def build_server(repository: LMSRepository):
    """Expose the repository as an MCP server (mcp 2.x ``MCPServer``)."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP as MCPServer

    server = MCPServer("lms_server", instructions="Read-only Loan Management System lookups by exact Loan ID.")

    @server.tool()
    @mcp_error_codes
    def get_loan_property(loan_id: str) -> dict:
        """Return loan status/good standing, property identity/standing and borrower for an exact Loan ID."""
        return repository.get_loan_property(loan_id)

    @server.tool()
    @mcp_error_codes
    def get_assigned_lender(loan_id: str) -> dict:
        """Return the lender assigned to an exact Loan ID and its LMS status."""
        return repository.get_assigned_lender(loan_id)

    return server


def main() -> None:
    path = os.environ.get("LMS_PATH") or str(Path(__file__).resolve().parent.parent / "data" / "LMS.xlsx")
    build_server(LMSRepository(path)).run()


if __name__ == "__main__":
    main()
