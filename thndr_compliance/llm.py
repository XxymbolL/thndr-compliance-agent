"""Provider-neutral text and tool calls for the compliance agent."""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Any, Literal, Protocol, TypeVar

import anthropic
import httpx
import openai
from dotenv import dotenv_values

from thndr_compliance.timing import TurnBudget, TurnKind, request_expired, request_seconds

DEFAULT_LLM_TIMEOUT_SECONDS = 180.0
DEFAULT_ASSESSMENT_TIMEOUT_SECONDS = 600.0
DEFAULT_CHAT_TIMEOUT_SECONDS = 90.0
_Response = TypeVar("_Response")


class GatewayError(RuntimeError):
    """An LLM failure safe to display to the user."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class PromptMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ModelReply:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    _wire: dict[str, Any] | list[dict[str, Any]] | None = field(
        default=None, repr=False, compare=False
    )


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str


Message = PromptMessage | ModelReply | ToolResult


class ModelClient(Protocol):
    model: str

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
    ) -> ModelReply: ...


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


@contextmanager
def model_client_from_env(env_file: Path = Path(".env")) -> Iterator[ModelClient]:
    values = _settings(env_file, "BASE_URL", "API_KEY", "MODEL", "LLM_PROVIDER",
                       "LLM_TIMEOUT_SECONDS", "ASSESSMENT_TIMEOUT_SECONDS", "CHAT_TIMEOUT_SECONDS")
    provider = values["LLM_PROVIDER"] or "openai"
    if provider not in {"openai", "anthropic"}:
        raise GatewayError("LLM_PROVIDER must be openai or anthropic.")
    missing = [key for key in ("BASE_URL", "API_KEY", "MODEL") if not values[key]]
    if missing:
        raise GatewayError(f"Missing LLM configuration: {', '.join(missing)}.")

    base_url = values["BASE_URL"]
    try:
        url = httpx.URL(base_url)
    except httpx.InvalidURL:
        raise GatewayError("BASE_URL must be an HTTP or HTTPS API base URL.") from None
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo or url.query or url.fragment:
        raise GatewayError("BASE_URL must be an HTTP or HTTPS API base URL.")

    request_seconds = _timeout_seconds(values["LLM_TIMEOUT_SECONDS"], "LLM_TIMEOUT_SECONDS",
                                       DEFAULT_LLM_TIMEOUT_SECONDS)
    assessment_seconds = _timeout_seconds(values["ASSESSMENT_TIMEOUT_SECONDS"], "ASSESSMENT_TIMEOUT_SECONDS",
                                          DEFAULT_ASSESSMENT_TIMEOUT_SECONDS)
    chat_seconds = _timeout_seconds(values["CHAT_TIMEOUT_SECONDS"], "CHAT_TIMEOUT_SECONDS",
                                    DEFAULT_CHAT_TIMEOUT_SECONDS)
    timeout = httpx.Timeout(request_seconds, connect=min(45.0, request_seconds))
    sdk, adapter = ((openai.AsyncOpenAI, OpenAICompatible) if provider == "openai" else
                    (anthropic.AsyncAnthropic, AnthropicMessages))
    with asyncio.Runner() as runner:
        transport = httpx.AsyncClient(follow_redirects=False, trust_env=False, timeout=timeout)
        client = sdk(base_url=base_url, api_key=values["API_KEY"], timeout=timeout,
                     max_retries=0, http_client=transport)
        try:
            yield adapter(client, values["MODEL"], runner=runner, assessment_timeout_seconds=assessment_seconds,
                          chat_timeout_seconds=chat_seconds)
        finally:
            runner.run(client.close())


async def _gateway_request(
    send: Callable[[httpx.Timeout], Awaitable[_Response]], configured_timeout: httpx.Timeout,
) -> _Response:
    def timeout() -> httpx.Timeout:
        def cap(limit: float | None) -> float:
            return request_seconds(limit if limit is not None else DEFAULT_LLM_TIMEOUT_SECONDS)
        return httpx.Timeout(connect=cap(configured_timeout.connect), read=cap(configured_timeout.read),
                             write=cap(configured_timeout.write), pool=cap(configured_timeout.pool))

    try:
        if request_expired():
            raise TimeoutError
        async with asyncio.timeout(request_seconds(float("inf"))):
            try:
                return await send(timeout())
            except (openai.APIStatusError, anthropic.APIStatusError) as error:
                headers = error.response.headers
                if error.status_code not in (502, 503, 529) or headers.get("x-should-retry") == "false":
                    raise
                try:
                    delay = float(headers.get("retry-after", "0.5"))
                except ValueError:
                    delay = -1
                if not 0 <= delay <= 2:
                    raise
                if delay >= request_seconds(float("inf")):
                    raise TimeoutError from None
                await asyncio.sleep(delay)
                if request_expired():
                    raise TimeoutError
                return await send(timeout())
    except TimeoutError:
        raise GatewayError("The available turn time could not fit the LLM request or retry.") from None
    except (openai.APIStatusError, anthropic.APIStatusError) as error:
        if error.status_code in (408, 504, 524):
            raise GatewayError(f"LLM API reported a timeout (HTTP {error.status_code}).") from None
        raise GatewayError(f"LLM API returned HTTP {error.status_code}.") from None
    except (openai.APITimeoutError, anthropic.APITimeoutError) as error:
        if isinstance(error.__cause__, httpx.ConnectTimeout):
            raise GatewayError("Connecting to the LLM API timed out. Check the gateway address and network.") from None
        raise GatewayError("The LLM API request timed out. For slower models, increase LLM_TIMEOUT_SECONDS.") from None
    except (openai.APIConnectionError, anthropic.APIConnectionError):
        raise GatewayError("Could not connect to the LLM API. Check the gateway address and network.") from None
    except (openai.APIResponseValidationError, anthropic.APIResponseValidationError, json.JSONDecodeError):
        raise GatewayError("LLM API returned an invalid response.") from None


class OpenAICompatible:
    def __init__(self, client: openai.AsyncOpenAI, model: str, *,
                 runner: asyncio.Runner, assessment_timeout_seconds: float = DEFAULT_ASSESSMENT_TIMEOUT_SECONDS,
                 chat_timeout_seconds: float = DEFAULT_CHAT_TIMEOUT_SECONDS):
        self._client = client
        self._runner = runner
        self.model = model
        self.assessment_timeout_seconds = assessment_timeout_seconds
        self.chat_timeout_seconds = chat_timeout_seconds

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
    ) -> ModelReply:
        history = []
        for message in messages:
            if isinstance(message, PromptMessage):
                history.append({"role": message.role, "content": message.content})
            elif isinstance(message, ToolResult):
                history.append(
                    {"role": "tool", "tool_call_id": message.call_id, "content": message.content}
                )
            elif isinstance(message._wire, dict):
                history.append(message._wire)
            else:
                raise GatewayError("The conversation does not match the Chat Completions protocol.")

        options = {}
        if tools:
            options["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in tools
            ]

        response = self._runner.run(_gateway_request(
            lambda timeout: self._client.chat.completions.create(
                model=self.model, messages=history, timeout=timeout, **options
            ), self._client.timeout,
        ), context=copy_context())
        if not isinstance(response, openai.types.chat.ChatCompletion) or not (
            isinstance(response.choices, list) and response.choices
        ):
            raise GatewayError("LLM API returned an invalid response.")
        reply = getattr(response.choices[0], "message", None)
        if (
            not isinstance(reply, openai.types.chat.ChatCompletionMessage)
            or reply.role != "assistant"
            or (reply.content is not None and not isinstance(reply.content, str))
            or (reply.tool_calls is not None and not isinstance(reply.tool_calls, list))
        ):
            raise GatewayError("LLM API returned an invalid response.")

        calls = []
        for call in reply.tool_calls or ():
            function = getattr(call, "function", None)
            if not (
                getattr(call, "type", None) == "function"
                and isinstance(getattr(call, "id", None), str)
                and call.id
                and isinstance(getattr(function, "name", None), str)
                and isinstance(getattr(function, "arguments", None), str)
            ):
                raise GatewayError("LLM API returned an invalid tool call.")
            calls.append(ToolCall(call.id, function.name, function.arguments))
        return ModelReply(reply.content or "", tuple(calls), reply.model_dump(exclude_none=True))


class AnthropicMessages:
    def __init__(self, client: anthropic.AsyncAnthropic, model: str, *,
                 runner: asyncio.Runner, assessment_timeout_seconds: float = DEFAULT_ASSESSMENT_TIMEOUT_SECONDS,
                 chat_timeout_seconds: float = DEFAULT_CHAT_TIMEOUT_SECONDS):
        self._client = client
        self._runner = runner
        self.model = model
        self.assessment_timeout_seconds = assessment_timeout_seconds
        self.chat_timeout_seconds = chat_timeout_seconds

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
    ) -> ModelReply:
        system = []
        history: list[dict[str, Any]] = []
        for index, message in enumerate(messages):
            if isinstance(message, PromptMessage):
                if message.role == "system":
                    system.append(message.content)
                else:
                    history.append({"role": message.role, "content": message.content})
            elif isinstance(message, ToolResult):
                if index == 0 or not isinstance(messages[index - 1], ToolResult):
                    history.append({"role": "user", "content": []})
                history[-1]["content"].append(
                    {"type": "tool_result", "tool_use_id": message.call_id, "content": message.content}
                )
            elif isinstance(message._wire, list):
                history.append({"role": "assistant", "content": message._wire})
            else:
                raise GatewayError("The conversation does not match the Anthropic Messages protocol.")

        options = {}
        if system:
            options["system"] = "\n\n".join(system)
        if tools:
            options["tools"] = [
                {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}
                for tool in tools
            ]

        response = self._runner.run(_gateway_request(
            lambda timeout: self._client.messages.create(
                model=self.model, max_tokens=4096, messages=history, timeout=timeout, **options
            ), self._client.timeout,
        ), context=copy_context())
        if not isinstance(response, anthropic.types.Message) or not isinstance(response.content, list):
            raise GatewayError("LLM API returned an invalid response.")

        blocks = []
        text = []
        calls = []
        for block in response.content:
            if not hasattr(block, "model_dump"):
                raise GatewayError("LLM API returned an invalid response.")
            blocks.append(block.model_dump(exclude_none=True))
            if isinstance(block, anthropic.types.TextBlock):
                if not isinstance(block.text, str):
                    raise GatewayError("LLM API returned an invalid response.")
                text.append(block.text)
            elif isinstance(block, anthropic.types.ToolUseBlock):
                if not (
                    isinstance(block.id, str) and block.id
                    and isinstance(block.name, str) and isinstance(block.input, dict)
                ):
                    raise GatewayError("LLM API returned an invalid tool call.")
                calls.append(ToolCall(block.id, block.name, json.dumps(block.input)))
        return ModelReply("\n".join(text), tuple(calls), blocks)
