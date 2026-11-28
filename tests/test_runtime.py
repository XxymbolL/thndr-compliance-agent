import asyncio

import pytest
from pydantic import BaseModel
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel

from thndr_compliance.runtime import AgentRuntime, GatewayError, agent_runtime_from_env
from thndr_compliance.timing import TurnBudget


class Result(BaseModel):
    text: str


@pytest.mark.parametrize(("protocol", "expected"), [("openai", OpenAIChatModel), ("anthropic", AnthropicModel)])
def test_configured_protocol_chooses_the_backend(tmp_path, monkeypatch, protocol, expected):
    for key in ("LLM_PROVIDER", "BASE_URL", "API_KEY", "MODEL", "LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(key, raising=False)
    config = tmp_path / ".env"
    config.write_text(f"LLM_PROVIDER={protocol}\nBASE_URL=https://gateway.example.org\nAPI_KEY=test\nMODEL=test\n")
    with agent_runtime_from_env(config) as runtime:
        assert isinstance(runtime.model, expected)


def test_runtime_deadline_cancels_an_inflight_model_request():
    completed = False
    async def reply(messages, info):
        nonlocal completed
        await asyncio.sleep(1)
        completed = True

    turn = TurnBudget("chat", 0.1)
    with AgentRuntime(FunctionModel(reply)) as runtime:
        with pytest.raises(GatewayError, match="time budget expired"):
            runtime.run("Answer briefly.", "Question", Result, turn=turn, phase="drafting")
    assert not completed
    assert "drafting" in turn.expired_phases


def test_gateway_failure_hides_the_upstream_response():
    def reply(messages, info):
        raise ModelHTTPError(429, "test", {"message": "Example sensitive error detail"})

    with AgentRuntime(FunctionModel(reply)) as runtime:
        with pytest.raises(GatewayError, match=r"^LLM API returned HTTP 429\.$"):
            runtime.run("Answer briefly.", "Question", Result, turn=TurnBudget("chat", 10), phase="drafting")
