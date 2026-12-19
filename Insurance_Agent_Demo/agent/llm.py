"""LLM client abstraction.

``create_llm`` returns ``None`` when no LLM is configured; the orchestrator then
uses its deterministic planner and template drafts. With ``LLM_PROVIDER=openai``
it returns :class:`OpenAIJSONClient`, which requests JSON-object output, retries
transient errors with backoff and records token usage. Callers must still
validate every returned field (see guardrails.validate_generated_text).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent.config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model call failed or returned unusable output."""


class LLMClient(Protocol):
    model: str

    def complete_json(self, system: str, user: str, *, max_tokens: int = 600) -> dict[str, Any]:
        """Return the model's reply parsed as a JSON object."""


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latencies_ms: list[int] = field(default_factory=list)


class OpenAIJSONClient:
    """OpenAI Chat Completions client that always asks for a JSON object."""

    TRANSIENT_ERRORS: tuple[type[BaseException], ...] = ()

    def __init__(self, settings: Settings, max_retries: int = 2) -> None:
        import openai

        self.model = settings.openai_model
        self.max_retries = max_retries
        self._legacy_params = True  # temperature + max_tokens; switched off if the model rejects them
        self._bad_request = openai.BadRequestError
        self.usage = Usage()
        self._client = openai.OpenAI(
            api_key=settings.openai_api_key.get(), timeout=settings.llm_timeout_seconds, max_retries=0
        )
        self.TRANSIENT_ERRORS = (
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.RateLimitError,
            openai.InternalServerError,
        )

    def complete_json(self, system: str, user: str, *, max_tokens: int = 600) -> dict[str, Any]:
        last_error: BaseException | None = None
        for attempt in range(self.max_retries + 1):
            started = time.monotonic()
            params: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"},
            }
            if self._legacy_params:
                params.update(temperature=0, max_tokens=max_tokens)
            else:  # reasoning-style models reject temperature/max_tokens
                params.update(max_completion_tokens=max_tokens * 4)
            try:
                response = self._client.chat.completions.create(**params)
            except self._bad_request as exc:
                message = str(exc).lower()
                if self._legacy_params and ("max_tokens" in message or "temperature" in message):
                    self._legacy_params = False
                    last_error = exc
                    continue
                raise LLMError(f"LLM request rejected: {type(exc).__name__}") from exc
            except self.TRANSIENT_ERRORS as exc:
                last_error = exc
                logger.warning("LLM transient error (attempt %s): %s", attempt + 1, type(exc).__name__)
                time.sleep(min(2**attempt, 8))
                continue
            except Exception as exc:  # authentication, bad request, ...
                raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc
            self.usage.calls += 1
            self.usage.latencies_ms.append(round((time.monotonic() - started) * 1000))
            if response.usage:
                self.usage.prompt_tokens += response.usage.prompt_tokens or 0
                self.usage.completion_tokens += response.usage.completion_tokens or 0
            content = (response.choices[0].message.content or "").strip()
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                raise LLMError("LLM returned invalid JSON") from exc
            if not isinstance(parsed, dict):
                raise LLMError("LLM returned JSON that is not an object")
            return parsed
        raise LLMError(f"LLM unavailable after retries: {type(last_error).__name__}")


def create_llm(settings: Settings) -> LLMClient | None:
    if settings.llm_enabled:
        return OpenAIJSONClient(settings)
    return None
