"""Provider-neutral text and tool calls for the compliance agent."""

import json
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from time import sleep
from typing import Any, Literal, Protocol, TypeVar

import anthropic
import httpx
import openai
from dotenv import dotenv_values

DEFAULT_LLM_TIMEOUT_SECONDS = 180.0
DEFAULT_ASSESSMENT_TIMEOUT_SECONDS = 600.0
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
        required_tool: str | None = None,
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


@contextmanager
def model_client_from_env(env_file: Path = Path(".env")) -> Iterator[ModelClient]:
    try:
        file_values = dotenv_values(env_file, interpolate=False)
    except (OSError, UnicodeError):
        raise GatewayError("Could not read the local LLM configuration.") from None

    keys = ("BASE_URL", "API_KEY", "MODEL", "LLM_PROVIDER", "LLM_TIMEOUT_SECONDS", "ASSESSMENT_TIMEOUT_SECONDS")
    values = {key: (os.environ.get(key, file_values.get(key)) or "").strip() for key in keys}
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
    timeout = httpx.Timeout(request_seconds, connect=min(45.0, request_seconds))
    sdk = openai.OpenAI if provider == "openai" else anthropic.Anthropic
    with httpx.Client(follow_redirects=False, trust_env=False, timeout=timeout) as transport:
        with sdk(
            base_url=base_url,
            api_key=values["API_KEY"],
            timeout=timeout,
            max_retries=0,
            http_client=transport,
        ) as client:
            if isinstance(client, openai.OpenAI):
                yield OpenAICompatible(client, values["MODEL"], assessment_timeout_seconds=assessment_seconds)
            else:
                yield AnthropicMessages(client, values["MODEL"], assessment_timeout_seconds=assessment_seconds)


def _gateway_request(send: Callable[[], _Response]) -> _Response:
    try:
        try:
            return send()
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
            sleep(delay)
            return send()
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
    def __init__(self, client: openai.OpenAI, model: str, *,
                 assessment_timeout_seconds: float = DEFAULT_ASSESSMENT_TIMEOUT_SECONDS):
        self._client = client
        self.model = model
        self.assessment_timeout_seconds = assessment_timeout_seconds

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        required_tool: str | None = None,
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
        if required_tool:
            options["tool_choice"] = {"type": "function", "function": {"name": required_tool}}

        response = _gateway_request(lambda: self._client.chat.completions.create(
            model=self.model, messages=history, **options
        ))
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
    def __init__(self, client: anthropic.Anthropic, model: str, *,
                 assessment_timeout_seconds: float = DEFAULT_ASSESSMENT_TIMEOUT_SECONDS):
        self._client = client
        self.model = model
        self.assessment_timeout_seconds = assessment_timeout_seconds

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Tool] = (),
        required_tool: str | None = None,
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
        if required_tool:
            options["tool_choice"] = {"type": "tool", "name": required_tool}

        response = _gateway_request(lambda: self._client.messages.create(
            model=self.model, max_tokens=4096, messages=history, **options
        ))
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
