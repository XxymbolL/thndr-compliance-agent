from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance.agent import run_assessment
from thndr_compliance.github import GitHubClient
from thndr_compliance.runtime import AgentRuntime


def test_assessment_publishes_five_controls_with_verified_document_evidence():
    def reply(messages, info):
        output = info.output_tools[0].name
        if not info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output, {
                "accepted": ["model_documentation", "ai_transparency"],
            })])
        assert "read_source" not in {tool.name for tool in info.function_tools}
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart("read_document", {"path": "models/model_card.md"})])
        def cite(line, kind):
            return {"evidence_id": "file:models/model_card.md",
                    "start_line": line, "end_line": line, "kind": kind}
        return ModelResponse(parts=[ToolCallPart(output, {
            "model_documentation": {"status": "PASS", "citations": [cite(1, "model_card")]},
            "ai_transparency": {"status": "PASS", "citations": [cite(2, "intended_use"), cite(3, "limitation")]},
        })])
    card = "A sequence-to-sequence model.\nUsed for speech transcription.\nAccuracy drops in noisy rooms."
    with repo_transport(objective=True, extra_documents={"models/model_card.md": card}) as transport:
        with AgentRuntime(FunctionModel(reply)) as model:
            result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert [finding.status for _, _, finding in result.controls] == ["PASS", "PASS", "PASS", "PASS", "FAIL"]
    assert result.controls[2][2].source_url == SNAPSHOT.file_url("models/model_card.md", line=1)
    assert result.controls[3][2].citations[1].quote == "Accuracy drops in noisy rooms."
    assert "models/model_card.md" in result.coverage.reviewed


def test_assessment_requires_coverage_before_publishing_absence():
    def verify(complete):
        def reply(messages, info):
            output = info.output_tools[0].name
            if "accepted" in info.output_tools[0].parameters_json_schema["properties"]:
                assert complete
                return ModelResponse(parts=[ToolCallPart(output, {"accepted": ["model_documentation"]})])
            if not info.function_tools:
                return ModelResponse(parts=[ToolCallPart(output, {
                    "model_documentation": {"status": "FAIL"},
                    "ai_transparency": {"status": "FAIL"},
                })])
            if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                paths = ("README.md", "docs/usage.md") if complete else ("README.md",)
                return ModelResponse(parts=[ToolCallPart("read_document", {"path": path}) for path in paths])
            return ModelResponse(parts=[ToolCallPart(output, {
                "model_documentation": {"status": "FAIL"},
                "ai_transparency": {"status": "FAIL"},
            })])

        with repo_transport(objective=True, documents={
            "README.md": "# Demo", "docs/usage.md": "Install using the package manager.",
        }) as transport, AgentRuntime(FunctionModel(reply)) as model:
            return run_assessment(GitHubClient(transport), SNAPSHOT, model)

    incomplete = verify(False)
    assert not incomplete.coverage.complete
    assert [finding.status for _, _, finding in incomplete.controls[2:4]] == ["UNKNOWN", "UNKNOWN"]
    complete = verify(True)
    assert complete.coverage.complete
    assert [finding.status for _, _, finding in complete.controls[2:4]] == ["FAIL", "UNKNOWN"]


def test_malformed_assessment_output_preserves_objective_controls():
    def reply(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "model_documentation": {"status": "APPROVED"},
            "ai_transparency": {"status": "PASS"},
        })])

    with repo_transport(objective=True) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert [finding.status for _, _, finding in result.controls] == [
        "PASS", "PASS", "UNKNOWN", "UNKNOWN", "FAIL",
    ]
