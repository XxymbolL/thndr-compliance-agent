"""Configure and run the Pydantic AI agents inside a Streamlit turn."""

import asyncio
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import copy_context
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import TypeVar

import httpx2
from dotenv import dotenv_values
from pydantic import BaseModel
from pydantic_ai import Agent, Tool, UsageLimits
from pydantic_ai.exceptions import (
    AgentRunError, ModelHTTPError, ModelRequestTimeout, ModelTimeoutError, OutputTokenLimitExceeded,
    UsageLimitExceeded,
)
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from thndr_compliance.timing import Phase, TurnBudget, TurnKind, request_seconds

Output = TypeVar("Output", bound=BaseModel)


DEFAULT_LLM_TIMEOUT_SECONDS = 180.0
DEFAULT_ASSESSMENT_TIMEOUT_SECONDS = 600.0
DEFAULT_CHAT_TIMEOUT_SECONDS = 90.0


class GatewayError(RuntimeError):
    """An LLM failure safe to display to the user."""

    def __init__(self, message: str, *, reason: str | None = None):
        super().__init__(message)
        self.reason = reason


def _timeout_seconds(value: str, name: str, default: float) -> float:
    if not value:
        return default
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0.0
    if not isfinite(seconds) or seconds <= 0:
        raise GatewayError(f"{name} must be a positive finite number of seconds.")
    return seconds


def _settings(env_file: Path, *keys: str) -> dict[str, str]:
    try:
        file_values = dotenv_values(env_file, interpolate=False)
    except (OSError, UnicodeError):
        raise GatewayError("Could not read the local LLM configuration.") from None
    return {key: (os.environ.get(key, file_values.get(key)) or "").strip() for key in keys}


def turn_budget(kind: TurnKind, env_file: Path = Path(".env")) -> TurnBudget:
    started = monotonic()
    default = DEFAULT_ASSESSMENT_TIMEOUT_SECONDS if kind == "assessment" else DEFAULT_CHAT_TIMEOUT_SECONDS
    name = f"{kind.upper()}_TIMEOUT_SECONDS"
    return TurnBudget(kind, _timeout_seconds(_settings(env_file, name)[name], name, default), started)


class AgentRuntime:
    def __init__(self, model: Model, *, timeout: float = DEFAULT_LLM_TIMEOUT_SECONDS):
        self.model = model
        self.timeout = timeout
        self._runner = asyncio.Runner()

    def __enter__(self):
        self._runner.__enter__()
        return self

    def __exit__(self, *exc):
        self._runner.__exit__(*exc)

    def run(
        self, instructions: str, prompt: str, output_type: type[Output], *,
        turn: TurnBudget, phase: Phase, tools: Sequence[Tool] = (),
        request_limit: int | None = 1, max_tokens: int | None = None,
        validate: Callable[[Output], Output] | None = None,
    ) -> Output:
        if max_tokens is None:
            max_tokens = 8_192 if phase in ("synthesis", "verification") else 4_096
        agent = Agent(
            self.model, instructions=instructions, output_type=output_type, tools=tools,
            retries={"tools": 1, "output": int(request_limit is None or request_limit > 1)},
            model_settings=ModelSettings(
                timeout=self.timeout, request_timeout=self.timeout, max_tokens=max_tokens,
            ),
        )

        if validate is not None:
            agent.output_validator(validate)

        async def complete(timeout: float) -> Output:
            result = await agent.run(
                prompt, timeout=timeout,
                usage_limits=UsageLimits(request_limit=request_limit, tool_calls_limit=None if request_limit is None else 24),
            )
            return result.output

        with turn.measure(phase):
            remaining = request_seconds(float("inf"))
            if remaining <= 0:
                raise GatewayError(turn.expiration_message(phase))
            try:
                return self._runner.run(complete(remaining), context=copy_context())
            except TimeoutError:
                raise GatewayError(turn.expiration_message(phase)) from None
            except (ModelRequestTimeout, ModelTimeoutError):
                raise GatewayError("The LLM API request timed out.") from None
            except ModelHTTPError as error:
                raise GatewayError(f"LLM API returned HTTP {error.status_code}.") from None
            except UsageLimitExceeded:
                raise GatewayError("The model reached the request or tool limit.") from None
            except OutputTokenLimitExceeded:
                raise GatewayError(
                    f"The model reached its output token limit before finishing "
                    f"(requested cap {max_tokens:,} tokens).",
                    reason="output_truncated",
                ) from None
            except AgentRunError:
                raise GatewayError("The model run did not return a usable response.") from None

    def close_transport(self, transport: httpx2.AsyncClient) -> None:
        self._runner.run(transport.aclose())


@contextmanager
def agent_runtime_from_env(env_file: Path = Path(".env")) -> Iterator[AgentRuntime]:
    values = _settings(env_file, "BASE_URL", "API_KEY", "MODEL", "LLM_PROVIDER", "LLM_TIMEOUT_SECONDS")
    protocol = values["LLM_PROVIDER"] or "openai"
    if protocol not in {"openai", "anthropic"}:
        raise GatewayError("LLM_PROVIDER must be openai or anthropic.")
    missing = [name for name in ("BASE_URL", "API_KEY", "MODEL") if not values[name]]
    if missing:
        raise GatewayError(f"Missing LLM configuration: {', '.join(missing)}.")
    try:
        url = httpx2.URL(values["BASE_URL"])
    except httpx2.InvalidURL:
        raise GatewayError("BASE_URL must be an HTTP or HTTPS API base URL.") from None
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo or url.query or url.fragment:
        raise GatewayError("BASE_URL must be an HTTP or HTTPS API base URL.")

    timeout = _timeout_seconds(values["LLM_TIMEOUT_SECONDS"], "LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS)
    transport = httpx2.AsyncClient(follow_redirects=False, trust_env=False)
    settings = {"base_url": str(url), "api_key": values["API_KEY"], "http_client": transport}
    if protocol == "openai":
        model = OpenAIChatModel(values["MODEL"], provider=OpenAIProvider(**settings))
    else:
        model = AnthropicModel(values["MODEL"], provider=AnthropicProvider(**settings))
    with AgentRuntime(model, timeout=timeout) as runtime:
        try:
            yield runtime
        finally:
            runtime.close_transport(transport)
