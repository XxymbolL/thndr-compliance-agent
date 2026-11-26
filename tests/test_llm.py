import json

import anthropic
import httpx
import openai
import pytest

from thndr_compliance.llm import (
    AnthropicMessages,
    GatewayError,
    OpenAICompatible,
    PromptMessage,
    Tool,
    ToolResult,
    model_client_from_env,
)

TOOL = Tool("read_code", "Read a local value.", {"type": "object", "properties": {}})
PROMPT = PromptMessage("user", "Read the code.")


@pytest.fixture
def local_config(tmp_path, monkeypatch):
    for name in ("LLM_PROVIDER", "BASE_URL", "API_KEY", "MODEL", "LLM_TIMEOUT_SECONDS", "ASSESSMENT_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / ".env"


@pytest.mark.parametrize(
    ("provider", "client_type"),
    [("", OpenAICompatible), ("LLM_PROVIDER=anthropic\n", AnthropicMessages)],
)
def test_selects_protocol_from_local_config(local_config, provider, client_type):
    local_config.write_text(
        provider + 'BASE_URL="http://127.0.0.1:20128"\nAPI_KEY="test-key"\nMODEL="mac"\n',
        encoding="utf-8",
    )
    with model_client_from_env(local_config) as route:
        assert isinstance(route, client_type)
        assert route.model == "mac"
        assert route._client.timeout.read == 180
        assert route.assessment_timeout_seconds == 600


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_timeout_settings_use_config_and_environment_overrides(local_config, monkeypatch, provider):
    local_config.write_text(
        f"LLM_PROVIDER={provider}\nBASE_URL=http://gateway.test\nAPI_KEY=test-key\nMODEL=test\n"
        "LLM_TIMEOUT_SECONDS=75\nASSESSMENT_TIMEOUT_SECONDS=720\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "210.5")
    with model_client_from_env(local_config) as route:
        assert route._client.timeout.read == 210.5
        assert route._client.timeout.connect == 45
        assert route.assessment_timeout_seconds == 720


@pytest.mark.parametrize(("name", "value"), [
    ("LLM_TIMEOUT_SECONDS", "nan"),
    ("LLM_TIMEOUT_SECONDS", "0"),
    ("ASSESSMENT_TIMEOUT_SECONDS", "-2"),
    ("ASSESSMENT_TIMEOUT_SECONDS", "forever"),
])
def test_invalid_timeout_reports_setting_name(local_config, name, value):
    local_config.write_text(f"BASE_URL=http://gateway.test\nAPI_KEY=test-key\nMODEL=test\n{name}={value}\n")
    with pytest.raises(GatewayError, match=f"^{name} must be a positive finite number of seconds"):
        with model_client_from_env(local_config):
            pytest.fail("An invalid timeout must not create a client.")


def test_rejects_unknown_protocol(local_config):
    local_config.write_text("LLM_PROVIDER=unknown\n", encoding="utf-8")
    with pytest.raises(GatewayError, match=r"^LLM_PROVIDER must be openai or anthropic\.$"):
        with model_client_from_env(local_config):
            pytest.fail("An unknown provider must not create a client.")


def test_requires_gateway_configuration_without_exposing_secret(local_config):
    local_config.write_text('API_KEY="test-secret"\nMODEL="mac"\n', encoding="utf-8")

    with pytest.raises(GatewayError, match=r"^Missing LLM configuration: BASE_URL\.$"):
        with model_client_from_env(local_config):
            pytest.fail("Missing configuration must not create a client.")


def test_chat_completions_tool_round_trip():
    def reply(request):
        payload = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert payload["model"] == "mac"
        if payload["messages"][-1]["role"] == "tool":
            assert payload["messages"][-1] == {
                "role": "tool", "tool_call_id": "call_example", "content": "example"
            }
            message = {"role": "assistant", "content": "example"}
            reason = "stop"
        else:
            assert payload["tools"][0]["function"]["name"] == TOOL.name
            assert payload["tool_choice"]["function"]["name"] == TOOL.name
            message = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_example",
                        "type": "function",
                        "function": {"name": TOOL.name, "arguments": "{}"},
                    }
                ],
            }
            reason = "tool_calls"
        return httpx.Response(
            200,
            json={
                "id": "completion",
                "object": "chat.completion",
                "created": 1,
                "model": "mac",
                "choices": [{"index": 0, "message": message, "finish_reason": reason}],
            },
        )

    with openai.OpenAI(
        base_url="http://gateway.test/v1",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(reply)),
    ) as sdk:
        route = OpenAICompatible(sdk, "mac")
        assistant = route.complete([PROMPT], tools=[TOOL], required_tool=TOOL.name)
        (call,) = assistant.tool_calls
        assert call.name == TOOL.name
        final = route.complete([PROMPT, assistant, ToolResult(call.id, "example")], tools=[TOOL])
        assert final.content == "example"


def test_anthropic_groups_tool_results_and_preserves_assistant_content():
    tool_blocks = [
        {"type": "text", "text": "I will check."},
        {"type": "tool_use", "id": "toolu_first", "name": TOOL.name, "input": {"slot": 1}},
        {"type": "tool_use", "id": "toolu_second", "name": TOOL.name, "input": {"slot": 2}},
    ]

    def reply(request):
        payload = json.loads(request.content)
        assert request.url.path == "/v1/messages"
        assert payload["system"] == "Use the evidence."
        assert payload["tools"][0]["input_schema"] == TOOL.input_schema
        if len(payload["messages"]) > 1:
            assert payload["messages"][1] == {"role": "assistant", "content": tool_blocks}
            assert payload["messages"][2] == {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_first", "content": "first"},
                    {"type": "tool_result", "tool_use_id": "toolu_second", "content": "second"},
                ],
            }
            content = [{"type": "text", "text": "first and second"}]
            reason = "end_turn"
        else:
            assert payload["tool_choice"] == {"type": "tool", "name": TOOL.name}
            content = tool_blocks
            reason = "tool_use"
        return httpx.Response(
            200,
            json={
                "id": "msg_example",
                "type": "message",
                "role": "assistant",
                "model": "claude-test",
                "content": content,
                "stop_reason": reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 50, "output_tokens": 20},
            },
        )

    with anthropic.Anthropic(
        base_url="http://gateway.test",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(reply)),
    ) as sdk:
        route = AnthropicMessages(sdk, "claude-test")
        messages = [PromptMessage("system", "Use the evidence."), PROMPT]
        assistant = route.complete(messages, tools=[TOOL], required_tool=TOOL.name)
        assert [json.loads(call.arguments) for call in assistant.tool_calls] == [
            {"slot": 1}, {"slot": 2}
        ]
        final = route.complete(
            [*messages, assistant, ToolResult("toolu_first", "first"), ToolResult("toolu_second", "second")],
            tools=[TOOL],
        )
        assert final.content == "first and second"


@pytest.mark.parametrize(
    ("sdk_type", "adapter"),
    [(openai.OpenAI, OpenAICompatible), (anthropic.Anthropic, AnthropicMessages)],
)
def test_gateway_error_omits_upstream_body(sdk_type, adapter):
    def reject(_request):
        return httpx.Response(401, json={"error": {"message": "private upstream details"}})

    with sdk_type(
        base_url="http://gateway.test",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(reject)),
    ) as sdk:
        with pytest.raises(GatewayError, match=r"^LLM API returned HTTP 401\.$"):
            adapter(sdk, "model").complete([PROMPT])


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": [None]},
        {"choices": [{"message": {"role": "system", "content": "unexpected role"}}]},
    ],
)
def test_unusable_completion_returns_a_safe_gateway_error(payload):
    def reply(_request):
        return httpx.Response(200, json=payload)

    with openai.OpenAI(
        base_url="http://gateway.test/v1",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(reply)),
    ) as sdk:
        with pytest.raises(GatewayError, match=r"^LLM API returned an invalid response\.$"):
            OpenAICompatible(sdk, "mac").complete([PROMPT])


@pytest.mark.parametrize(
    ("sdk_type", "adapter"),
    [(openai.OpenAI, OpenAICompatible), (anthropic.Anthropic, AnthropicMessages)],
)
@pytest.mark.parametrize(("failure", "message"), [
    (httpx.ReadTimeout, "LLM_TIMEOUT_SECONDS"),
    (httpx.ConnectTimeout, "Connecting to the LLM API timed out"),
    (httpx.ConnectError, "Could not connect to the LLM API"),
    (504, "LLM API reported a timeout"),
    (524, "LLM API reported a timeout"),
])
def test_llm_timeout_reports_which_boundary_failed(sdk_type, adapter, failure, message):
    def reject(request):
        if isinstance(failure, int):
            return httpx.Response(failure, json={"error": {"message": "private upstream details"}})
        raise failure("private upstream details", request=request)

    with sdk_type(
        base_url="http://gateway.test", api_key="test-key", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(reject)),
    ) as sdk:
        with pytest.raises(GatewayError, match=message) as captured:
            adapter(sdk, "model").complete([PROMPT])
    assert "private upstream details" not in str(captured.value)


@pytest.mark.parametrize(
    ("sdk_type", "adapter", "path", "success"),
    [
        (openai.OpenAI, OpenAICompatible, "/v1/chat/completions", {
            "id": "completion", "object": "chat.completion", "created": 1, "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Verified."},
                         "finish_reason": "stop"}],
        }),
        (anthropic.Anthropic, AnthropicMessages, "/v1/messages", {
            "id": "msg_example", "type": "message", "role": "assistant", "model": "test",
            "content": [{"type": "text", "text": "Verified."}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }),
    ],
)
@pytest.mark.parametrize(("status", "headers", "persistent", "attempts"), [
    (503, {}, False, 2),
    (503, {"retry-after": "1"}, True, 2),
    (503, {"retry-after": "120"}, False, 1),
    (503, {"x-should-retry": "false"}, False, 1),
    (429, {}, False, 1),
])
def test_retries_a_transient_gateway_response_once(
    monkeypatch, sdk_type, adapter, path, success, status, headers, persistent, attempts,
):
    payloads = []
    delays = []
    monkeypatch.setattr("thndr_compliance.llm.sleep", delays.append)

    def respond(request):
        assert request.url.path == path
        payloads.append(json.loads(request.content))
        if len(payloads) == 1 or persistent:
            return httpx.Response(status, headers=headers, json={"error": {"message": "upstream details"}})
        return httpx.Response(200, json=success)

    base_url = "http://gateway.test/v1" if sdk_type is openai.OpenAI else "http://gateway.test"
    with sdk_type(base_url=base_url, api_key="test-key", max_retries=0,
                  http_client=httpx.Client(transport=httpx.MockTransport(respond))) as sdk:
        model = adapter(sdk, "test")
        if attempts == 2 and not persistent:
            assert model.complete([PROMPT], tools=[TOOL]).content == "Verified."
        else:
            with pytest.raises(GatewayError, match=rf"^LLM API returned HTTP {status}\.$"):
                model.complete([PROMPT], tools=[TOOL])

    assert payloads == [payloads[0]] * attempts
    assert delays == ([float(headers.get("retry-after", 0.5))] if attempts == 2 else [])
