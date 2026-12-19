"""Configuration loaded from environment variables (and an optional .env file).

Secrets are never hard-coded. In Colab the notebook copies Colab Secrets into
``os.environ`` before calling :func:`load_settings`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(ValueError):
    """Raised when configuration is missing or invalid."""


class Secret:
    """Wraps a secret so it never appears in repr(), logs or tracebacks."""

    __slots__ = ("_value",)

    def __init__(self, value: str | None) -> None:
        self._value = value or ""

    def get(self) -> str:
        return self._value

    def __bool__(self) -> bool:
        return bool(self._value)

    def __repr__(self) -> str:
        return "Secret(***)" if self._value else "Secret(<empty>)"

    __str__ = __repr__


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser (KEY=VALUE lines, # comments, optional quotes)."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _as_bool(value: str, name: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n", ""}:
        return False
    raise ConfigError(f"{name} must be true/false, got {value!r}")


def _as_int(value: str, name: str, minimum: int = 1) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from exc
    if number < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {number}")
    return number


@dataclass(frozen=True)
class Settings:
    project_root: Path
    lms_path: Path
    requirements_path: Path
    forms_dir: Path
    logs_dir: Path
    review_date: date
    partial_threshold: float = 0.60
    vip_require_distinct_validators: bool = False
    llm_provider: str = "none"
    openai_api_key: Secret = field(default_factory=lambda: Secret(""))
    openai_model: str = "gpt-4o-mini"
    llm_timeout_seconds: int = 30
    tool_transport: str = "mcp"
    max_evidence_iterations: int = 8
    max_tool_retries: int = 2
    max_run_seconds: int = 120
    max_llm_calls: int = 12
    log_level: str = "INFO"

    @property
    def trace_path(self) -> Path:
        return self.logs_dir / "execution_trace.jsonl"

    @property
    def llm_enabled(self) -> bool:
        return self.llm_provider == "openai" and bool(self.openai_api_key)

    def validate_paths(self) -> None:
        for label, path in (("LMS_PATH", self.lms_path), ("REQUIREMENTS_PATH", self.requirements_path)):
            if not path.is_file():
                raise ConfigError(f"{label} not found: {path}")
        if not self.forms_dir.is_dir():
            raise ConfigError(f"FORMS_DIR not found: {self.forms_dir}")


def load_settings(env: Mapping[str, str] | None = None, root: Path | None = None, **overrides) -> Settings:
    """Build :class:`Settings` from ``env`` (default: .env file + os.environ).

    Keyword ``overrides`` take precedence and use Settings field names.
    """
    root = (root or PROJECT_ROOT).resolve()
    if env is None:
        merged = _parse_dotenv(root / ".env")
        merged.update(os.environ)
    else:
        merged = dict(env)

    def get(name: str, default: str) -> str:
        return merged.get(name, default) or default

    provider = get("LLM_PROVIDER", "none").strip().lower()
    if provider not in {"none", "openai"}:
        raise ConfigError(f"LLM_PROVIDER must be 'none' or 'openai', got {provider!r}")
    transport = get("TOOL_TRANSPORT", "mcp").strip().lower()
    if transport not in {"mcp", "direct"}:
        raise ConfigError(f"TOOL_TRANSPORT must be 'mcp' or 'direct', got {transport!r}")
    try:
        review_date = date.fromisoformat(get("REVIEW_DATE", date.today().isoformat()))
    except ValueError as exc:
        raise ConfigError("REVIEW_DATE must be an ISO date (YYYY-MM-DD)") from exc
    try:
        threshold = float(get("PARTIAL_THRESHOLD", "0.60"))
    except ValueError as exc:
        raise ConfigError("PARTIAL_THRESHOLD must be a number between 0 and 1") from exc
    if not 0 < threshold <= 1:
        raise ConfigError("PARTIAL_THRESHOLD must be between 0 (exclusive) and 1")

    values = dict(
        project_root=root,
        lms_path=_resolve(root, get("LMS_PATH", "data/LMS.xlsx")),
        requirements_path=_resolve(root, get("REQUIREMENTS_PATH", "data/Requirements.xlsx")),
        forms_dir=_resolve(root, get("FORMS_DIR", "data/ACORD_Forms")),
        logs_dir=_resolve(root, get("LOGS_DIR", "logs")),
        review_date=review_date,
        partial_threshold=threshold,
        vip_require_distinct_validators=_as_bool(
            get("VIP_REQUIRE_DISTINCT_VALIDATORS", "false"), "VIP_REQUIRE_DISTINCT_VALIDATORS"
        ),
        llm_provider=provider,
        openai_api_key=Secret(merged.get("OPENAI_API_KEY", "")),
        openai_model=get("OPENAI_MODEL", "gpt-4o-mini"),
        llm_timeout_seconds=_as_int(get("LLM_TIMEOUT_SECONDS", "30"), "LLM_TIMEOUT_SECONDS"),
        tool_transport=transport,
        max_evidence_iterations=_as_int(get("MAX_EVIDENCE_ITERATIONS", "8"), "MAX_EVIDENCE_ITERATIONS"),
        max_tool_retries=_as_int(get("MAX_TOOL_RETRIES", "2"), "MAX_TOOL_RETRIES", minimum=0),
        max_run_seconds=_as_int(get("MAX_RUN_SECONDS", "120"), "MAX_RUN_SECONDS"),
        max_llm_calls=_as_int(get("MAX_LLM_CALLS", "12"), "MAX_LLM_CALLS", minimum=0),
        log_level=get("LOG_LEVEL", "INFO").upper(),
    )
    values.update(overrides)
    settings = Settings(**values)  # type: ignore[arg-type]
    if settings.llm_provider == "openai" and not settings.openai_api_key:
        raise ConfigError("LLM_PROVIDER=openai requires OPENAI_API_KEY")
    return settings
