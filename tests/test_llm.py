import json

import httpx
import pytest
from openai import OpenAI

from thndr_compliance.llm import GatewayError, OmniRoute


def test_loads_quoted_gateway_configuration(tmp_path, monkeypatch):
    for name in ("BASE_URL", "API_KEY", "MODEL"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        'BASE_URL="http://127.0.0.1:20128/v1"\nAPI_KEY="test-key"\nMODEL="mac"\n',
        encoding="utf-8",
    )

    with OmniRoute.from_env(env_file) as route:
        assert route.model == "mac"


def test_requires_gateway_configuration_without_exposing_secret(tmp_path, monkeypatch):
    for name in ("BASE_URL", "API_KEY", "MODEL"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('API_KEY="test-secret"\nMODEL="mac"\n', encoding="utf-8")

    with pytest.raises(GatewayError, match=r"^Missing OmniRoute configuration: BASE_URL\.$"):
        OmniRoute.from_env(env_file)


def test_round_trip_returns_tool_calls_and_accepts_a_matching_result():
    def reply(request):
        payload = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert payload["model"] == "mac"
        if payload["messages"][-1]["role"] == "tool":
            assert payload["messages"][-1]["tool_call_id"] == "call_example"
            assert payload["messages"][-1]["content"] == '{"code":"example"}'
            message = {"role": "assistant", "content": "example"}
            reason = "stop"
        else:
            assert payload["tools"][0]["function"]["name"] == "read_code"
            assert payload["tool_choice"]["function"]["name"] == "read_code"
            message = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_example",
                        "type": "function",
                        "function": {"name": "read_code", "arguments": "{}"},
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

    with OpenAI(
        base_url="http://gateway.test/v1",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(reply)),
    ) as sdk:
        route = OmniRoute(sdk, "mac")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_code",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        user_message = {"role": "user", "content": "Read the code."}
        assistant = route.complete(
            [user_message],
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "read_code"}},
        )
        (call,) = assistant.tool_calls
        assert call.function.name == "read_code"
        final = route.complete(
            [
                user_message,
                assistant.model_dump(exclude_none=True),
                {"role": "tool", "tool_call_id": call.id, "content": '{"code":"example"}'},
            ],
            tools=tools,
        )
        assert final.content == "example"


def test_gateway_error_omits_upstream_body():
    def reject(_request):
        return httpx.Response(401, json={"error": {"message": "private upstream details"}})

    with OpenAI(
        base_url="http://gateway.test/v1",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(reject)),
    ) as sdk:
        with pytest.raises(GatewayError, match=r"^OmniRoute returned HTTP 401\.$"):
            OmniRoute(sdk, "mac").complete([{"role": "user", "content": "Hello"}])


def test_unusable_completion_returns_a_safe_gateway_error():
    def reply(_request):
        return httpx.Response(200, json={"choices": [None]})

    with OpenAI(
        base_url="http://gateway.test/v1",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(reply)),
    ) as sdk:
        with pytest.raises(GatewayError, match=r"^OmniRoute returned an invalid chat completion\.$"):
            OmniRoute(sdk, "mac").complete([{"role": "user", "content": "Hello"}])
