"""Document tool server: get_insurance_documents, read_document, search_evidence.

Simulates the document repository (Doxis). Documents are located strictly by
exact Loan ID folder; a document ID is ``<LOAN_ID>/<file>.pdf`` and is resolved
inside that folder only (no traversal, no other loans). Text is extracted with
PyMuPDF and returned with page, line and bounding-box references so every
extracted value can be cited back to its source.

All document text is untrusted data: the server returns it verbatim and never
interprets instructions found inside it.

Run as an MCP server over stdio:  python -m mcp_servers.document_server
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Any

import pymupdf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_servers.common import mcp_error_codes, DOCUMENT_ID_RE, ToolInputError, require_loan_id

SECTION_RE = re.compile(r"^\d{2}\s*/\s*\S")
TABLE_HEADER = ("coverage type", "limit basis", "coverage amount")
MAX_QUERY_LENGTH = 200
MAX_SEARCH_HITS = 25


def _line_records(page: pymupdf.Page, page_number: int) -> list[dict[str, Any]]:
    """Text lines of one page with geometry, in reading order (top-to-bottom, left-to-right)."""
    records = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if not text:
                continue
            x0, y0, x1, y1 = (round(v, 1) for v in line["bbox"])
            records.append(
                {
                    "page": page_number,
                    "text": re.sub(r"\s+", " ", text),
                    "bbox": [x0, y0, x1, y1],
                    "bold": any("Bold" in span.get("font", "") for span in line["spans"]),
                    "size": round(line["spans"][0].get("size", 0), 1),
                }
            )
    records.sort(key=lambda r: (round(r["bbox"][1] / 3), r["bbox"][0]))
    for index, record in enumerate(records, start=1):
        record["line"] = index
    return records


def _label_value_fields(lines: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pair upper-case labels with the value printed directly beneath them."""
    fields: dict[str, dict[str, Any]] = {}
    for label in lines:
        text = label["text"]
        if not (text.isupper() and re.fullmatch(r"[A-Z ]{3,40}", text)):
            continue
        below = [
            line
            for line in lines
            if line is not label
            and line["page"] == label["page"]
            and abs(line["bbox"][0] - label["bbox"][0]) <= 4
            and 0 < line["bbox"][1] - label["bbox"][3] <= 20
        ]
        if below:
            value = min(below, key=lambda line: line["bbox"][1])
            key = text.lower().replace(" ", "_")
            fields[key] = {"value": value["text"], "page": value["page"], "line": value["line"], "bbox": value["bbox"]}
    return fields


def _coverage_rows(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows of the coverage schedule table, split into columns by the header geometry."""
    rows: list[dict[str, Any]] = []
    by_page: dict[int, list[dict[str, Any]]] = {}
    for line in lines:
        by_page.setdefault(line["page"], []).append(line)
    for page, page_lines in by_page.items():
        header = {line["text"].lower(): line for line in page_lines if line["text"].lower() in TABLE_HEADER}
        if len(header) != 3:
            continue
        header_y = max(h["bbox"][3] for h in header.values())
        columns = sorted((h["bbox"][0], name) for name, h in header.items())
        end_y = min(
            (line["bbox"][1] for line in page_lines if line["bbox"][1] > header_y and SECTION_RE.match(line["text"])),
            default=float("inf"),
        )
        body = [line for line in page_lines if header_y < line["bbox"][1] < end_y]
        grouped: list[list[dict[str, Any]]] = []
        for line in sorted(body, key=lambda r: r["bbox"][1]):
            if grouped and abs(grouped[-1][0]["bbox"][1] - line["bbox"][1]) <= 5:
                grouped[-1].append(line)
            else:
                grouped.append([line])
        for row_lines in grouped:
            cells: dict[str, str] = {}
            for line in row_lines:
                column = max((c for c in columns if c[0] <= line["bbox"][0] + 4), default=columns[0])[1]
                cells[column] = (cells.get(column, "") + " " + line["text"]).strip()
            x0 = min(line["bbox"][0] for line in row_lines)
            y0 = min(line["bbox"][1] for line in row_lines)
            x1 = max(line["bbox"][2] for line in row_lines)
            y1 = max(line["bbox"][3] for line in row_lines)
            rows.append(
                {
                    "row_index": len(rows) + 1,
                    "page": page,
                    "coverage_type": cells.get("coverage type"),
                    "limit_basis": cells.get("limit basis"),
                    "coverage_amount": cells.get("coverage amount"),
                    "bbox": [x0, y0, x1, y1],
                    "raw_text": " | ".join(line["text"] for line in sorted(row_lines, key=lambda r: r["bbox"][0])),
                }
            )
    return rows


class DocumentRepository:
    """Case-scoped, read-only access to loan insurance documents."""

    def __init__(self, forms_dir: str | Path) -> None:
        self.forms_dir = Path(forms_dir).resolve()

    def _loan_dir(self, loan_id: str) -> Path:
        loan_id = require_loan_id(loan_id)
        path = (self.forms_dir / loan_id).resolve()
        if not path.is_relative_to(self.forms_dir):
            raise ToolInputError("loan folder outside the document repository")
        return path

    def _resolve_document(self, loan_id: str, document_id: str) -> Path:
        loan_id = require_loan_id(loan_id)
        if not isinstance(document_id, str) or not DOCUMENT_ID_RE.fullmatch(document_id):
            raise ToolInputError(f"document_id must look like '{loan_id}/<name>.pdf' (got {document_id!r})")
        if document_id.split("/", 1)[0] != loan_id:
            raise ToolInputError("document_id belongs to a different loan; cross-case access denied")
        loan_dir = self._loan_dir(loan_id)
        path = (loan_dir / document_id.split("/", 1)[1]).resolve()
        if not path.is_relative_to(loan_dir) or not path.is_file():
            raise ToolInputError(f"document {document_id!r} not found for loan {loan_id}")
        return path

    def get_insurance_documents(self, loan_id: str) -> dict[str, Any]:
        """List the PDFs filed for an exact Loan ID (metadata only)."""
        loan_dir = self._loan_dir(loan_id)
        documents = []
        if loan_dir.is_dir():
            for path in sorted(loan_dir.glob("*.pdf")):
                data = path.read_bytes()
                with pymupdf.open(stream=data, filetype="pdf") as doc:
                    first_page_text = doc[0].get_text("text") if doc.page_count else ""
                    page_count = doc.page_count
                title = next((ln.strip() for ln in first_page_text.splitlines() if ln.strip().upper().startswith("FORM")), None)
                documents.append(
                    {
                        "document_id": f"{loan_dir.name}/{path.name}",
                        "file_name": path.name,
                        "page_count": page_count,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "title_line": title,
                        "has_text_layer": bool(first_page_text.strip()),
                    }
                )
        return {"loan_id": loan_dir.name, "documents": documents, "source": {"system": "DocumentRepository"}}

    def read_document(self, loan_id: str, document_id: str, page: int | None = None) -> dict[str, Any]:
        """Extract page text, labelled fields and coverage-table rows with source coordinates."""
        path = self._resolve_document(loan_id, document_id)
        with pymupdf.open(path) as doc:
            if page is not None and not (isinstance(page, int) and 1 <= page <= doc.page_count):
                raise ToolInputError(f"page must be between 1 and {doc.page_count}")
            numbers = [page] if page else list(range(1, doc.page_count + 1))
            lines: list[dict[str, Any]] = []
            for number in numbers:
                lines.extend(_line_records(doc[number - 1], number))
            page_count = doc.page_count
        return {
            "loan_id": loan_id,
            "document_id": document_id,
            "page_count": page_count,
            "pages_read": numbers,
            "lines": lines,
            "fields": _label_value_fields(lines),
            "coverage_rows": _coverage_rows(lines),
            "has_text_layer": bool(lines),
            "untrusted_content": True,
        }

    def search_evidence(self, loan_id: str, query: str, document_id: str | None = None) -> dict[str, Any]:
        """Case-scoped keyword search: lines containing every query term (case-insensitive)."""
        if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_LENGTH:
            raise ToolInputError(f"query must be 1-{MAX_QUERY_LENGTH} characters")
        terms = [t for t in re.split(r"\W+", query.lower()) if t]
        if not terms:
            raise ToolInputError("query has no searchable terms")
        targets = (
            [document_id]
            if document_id
            else [d["document_id"] for d in self.get_insurance_documents(loan_id)["documents"]]
        )
        hits: list[dict[str, Any]] = []
        for target in targets:
            if len(hits) >= MAX_SEARCH_HITS:
                break
            content = self.read_document(loan_id, target)
            rows_by_page = {(r["page"], r["bbox"][1]): r for r in content["coverage_rows"]}
            for line in content["lines"]:
                lowered = line["text"].lower()
                if all(term in lowered for term in terms):
                    row = next(
                        (r for (p, y), r in rows_by_page.items() if p == line["page"] and abs(y - line["bbox"][1]) <= 5),
                        None,
                    )
                    hits.append(
                        {
                            "document_id": target,
                            "page": line["page"],
                            "line": line["line"],
                            "text": line["text"],
                            "table_row": row,
                        }
                    )
                    if len(hits) >= MAX_SEARCH_HITS:
                        break
        return {"loan_id": loan_id, "query": query, "hits": hits, "untrusted_content": True}


def build_server(repository: DocumentRepository):
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP as MCPServer

    server = MCPServer("document_server", instructions="Case-scoped, read-only insurance document access.")

    @server.tool()
    @mcp_error_codes
    def get_insurance_documents(loan_id: str) -> dict:
        """List insurance PDFs filed for an exact Loan ID."""
        return repository.get_insurance_documents(loan_id)

    @server.tool()
    @mcp_error_codes
    def read_document(loan_id: str, document_id: str, page: int | None = None) -> dict:
        """Extract text, labelled fields and coverage rows (with page/line references) from one loan document."""
        return repository.read_document(loan_id, document_id, page)

    @server.tool()
    @mcp_error_codes
    def search_evidence(loan_id: str, query: str, document_id: str | None = None) -> dict:
        """Find lines containing all query terms in one loan's documents."""
        return repository.search_evidence(loan_id, query, document_id)

    return server


def main() -> None:
    forms_dir = os.environ.get("FORMS_DIR") or str(Path(__file__).resolve().parent.parent / "data" / "ACORD_Forms")
    build_server(DocumentRepository(forms_dir)).run()


if __name__ == "__main__":
    main()
