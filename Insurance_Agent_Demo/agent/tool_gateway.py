"""Tool transports: MCP over stdio (default) or direct in-process calls.

Both gateways expose the same ``call(name, arguments) -> dict`` interface, so
the orchestrator and guardrails are transport-agnostic. The MCP gateway runs the
three servers in ``mcp_servers/`` as subprocesses and is a genuine MCP client;
the direct gateway calls the same repository code without the protocol and is
labelled ``transport="direct"`` in every trace record.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import sys
import threading
from abc import ABC, abstractmethod
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import AsyncExitStack
from typing import Any, Callable

from agent.config import Settings
from mcp_servers.common import DataContractError, ToolInputError

# Tool name -> (server module, server key)
TOOL_REGISTRY: dict[str, str] = {
    "get_loan_property": "lms",
    "get_assigned_lender": "lms",
    "get_lender_requirements": "requirements",
    "get_lender_vip_status": "requirements",
    "get_insurance_documents": "documents",
    "read_document": "documents",
    "search_evidence": "documents",
}
SERVER_MODULES = {
    "lms": "mcp_servers.lms_server",
    "requirements": "mcp_servers.requirements_server",
    "documents": "mcp_servers.document_server",
}


class ToolError(RuntimeError):
    """Base class for tool failures surfaced to the orchestrator."""

    retryable = False


class ToolArgumentError(ToolError):
    """Tool rejected its arguments (not retryable)."""


class ToolDataError(ToolError):
    """Source data violated its contract (not retryable; escalate)."""


class ToolTransientError(ToolError):
    """Timeouts, transport failures and other errors worth retrying."""

    retryable = True


class ToolGateway(ABC):
    transport: str = "abstract"

    @abstractmethod
    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a tool and return its JSON result."""

    def close(self) -> None:  # noqa: B027 - optional hook; default is a no-op
        """Release transport resources."""
        return None

    def __enter__(self) -> "ToolGateway":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class DirectToolGateway(ToolGateway):
    """Calls repository methods in-process (no MCP protocol)."""

    transport = "direct"

    def __init__(self, settings: Settings) -> None:
        from mcp_servers.document_server import DocumentRepository
        from mcp_servers.lms_server import LMSRepository
        from mcp_servers.requirements_server import RequirementsRepository

        lms = LMSRepository(settings.lms_path)
        requirements = RequirementsRepository(settings.requirements_path)
        documents = DocumentRepository(settings.forms_dir)
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "get_loan_property": lms.get_loan_property,
            "get_assigned_lender": lms.get_assigned_lender,
            "get_lender_requirements": requirements.get_lender_requirements,
            "get_lender_vip_status": requirements.get_lender_vip_status,
            "get_insurance_documents": documents.get_insurance_documents,
            "read_document": documents.read_document,
            "search_evidence": documents.search_evidence,
        }

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = self._handlers.get(name)
        if handler is None:
            raise ToolArgumentError(f"unknown tool {name!r}")
        try:
            return handler(**arguments)
        except ToolInputError as exc:
            raise ToolArgumentError(str(exc)) from exc
        except DataContractError as exc:
            raise ToolDataError(str(exc)) from exc
        except TypeError as exc:
            raise ToolArgumentError(f"bad arguments for {name}: {exc}") from exc
        except OSError as exc:
            raise ToolTransientError(f"{name} I/O failure: {exc}") from exc


class MCPToolGateway(ToolGateway):
    """MCP client that hosts the three tool servers as stdio subprocesses.

    The MCP SDK is async; this gateway owns a private event loop on a background
    thread so it also works inside Jupyter/Colab, where a loop is already running.
    """

    transport = "mcp"

    def __init__(self, settings: Settings, call_timeout: float = 60.0) -> None:
        self._settings = settings
        self._timeout = call_timeout
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-client", daemon=True)
        self._thread.start()
        self._stack: AsyncExitStack | None = None
        self._sessions: dict[str, Any] = {}
        self._closed = False
        try:
            self._run(self._connect(), timeout=90)
        except ToolError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise ToolTransientError(f"could not start MCP tool servers: {exc}") from exc
        # Jupyter users often forget to close; never leave server subprocesses behind.
        atexit.register(self.close)

    def _run(self, coroutine, timeout: float):
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(timeout=timeout)
        except FutureTimeout as exc:
            future.cancel()
            raise ToolTransientError("MCP call timed out") from exc

    def _server_env(self) -> dict[str, str]:
        env = {key: value for key, value in os.environ.items() if key not in {"OPENAI_API_KEY"}}
        env.update(
            {
                "LMS_PATH": str(self._settings.lms_path),
                "REQUIREMENTS_PATH": str(self._settings.requirements_path),
                "FORMS_DIR": str(self._settings.forms_dir),
                "PYTHONPATH": str(self._settings.project_root),
            }
        )
        return env  # tool servers never receive the LLM API key

    async def _connect(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._stack = AsyncExitStack()
        env = self._server_env()
        # Server stderr goes to a file: Jupyter's sys.stderr has no file descriptor,
        # which subprocess pipes require.
        self._settings.logs_dir.mkdir(parents=True, exist_ok=True)
        errlog = open(self._settings.logs_dir / "mcp_servers.log", "a", encoding="utf-8")  # noqa: SIM115
        self._stack.callback(errlog.close)
        for key, module in SERVER_MODULES.items():
            params = StdioServerParameters(
                command=sys.executable, args=["-m", module], env=env, cwd=str(self._settings.project_root)
            )
            read, write = await self._stack.enter_async_context(stdio_client(params, errlog=errlog))
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listed = await session.list_tools()
            names = {tool.name for tool in listed.tools}
            expected = {tool for tool, server in TOOL_REGISTRY.items() if server == key}
            if not expected <= names:
                raise ToolDataError(f"MCP server {module} is missing tools: {sorted(expected - names)}")
            self._sessions[key] = session

    async def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        session = self._sessions[TOOL_REGISTRY[name]]
        result = await session.call_tool(name, arguments)
        text = "".join(getattr(block, "text", "") for block in (result.content or []))
        if getattr(result, "is_error", False):
            raise ToolArgumentError(text or f"{name} rejected its arguments")  # MCP schema validation
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ToolTransientError(f"{name} returned non-JSON content") from exc
        if not isinstance(payload, dict):
            raise ToolDataError(f"{name} returned {type(payload).__name__}, expected object")
        error = payload.get("error") if set(payload) == {"error"} else None
        if isinstance(error, dict):
            message = str(error.get("message", ""))
            if error.get("code") == "DATA_CONTRACT_ERROR":
                raise ToolDataError(message)
            raise ToolArgumentError(message)
        return payload

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in TOOL_REGISTRY:
            raise ToolArgumentError(f"unknown tool {name!r}")
        if self._closed:
            raise ToolTransientError("MCP gateway is closed; create a new agent")
        try:
            return self._run(self._call(name, arguments), timeout=self._timeout)
        except ToolError:
            raise
        except Exception as exc:  # transport failures (broken pipe, closed session, ...)
            raise ToolTransientError(f"MCP transport error calling {name}: {exc}") from exc

    def close(self) -> None:
        if getattr(self, "_closed", True) or self._loop.is_closed():
            return
        self._closed = True
        if self._stack is not None:
            try:
                self._run(self._stack.aclose(), timeout=15)
            except Exception:  # noqa: BLE001 - best effort shutdown
                pass
            self._stack = None
        self._sessions.clear()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        if not self._loop.is_running():
            self._loop.close()
        try:
            atexit.unregister(self.close)
        except Exception:  # noqa: BLE001
            pass


def create_gateway(settings: Settings) -> ToolGateway:
    if settings.tool_transport == "mcp":
        return MCPToolGateway(settings)
    return DirectToolGateway(settings)
