import pytest
from pydantic_ai.exceptions import OutputTokenLimitExceeded
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance.assessment import AssessmentResult, ControlResult, Finding
from thndr_compliance.evidence_tools import EvidenceTools
from thndr_compliance.chat import ask
from thndr_compliance.github import GitHubClient
from thndr_compliance.runtime import AgentRuntime


def test_chat_publishes_supported_parts_and_only_shared_pinned_citations():
    def reply(messages, info):
        output = info.output_tools[0].name
        if not info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output, {
                "accepted": [0], "unanswered": ["the exact error rate"],
            })])
        tool_results = [part for message in messages for part in message.parts
                        if isinstance(part, ToolReturnPart)]
        if not tool_results:
            return ModelResponse(parts=[ToolCallPart("read_document", {"path": "reports/eval.md"})])
        return ModelResponse(parts=[ToolCallPart(output, {
            "status": "answer",
            "unanswered": ["unrequested repository details"],
            "claims": [
                {"text": "The evaluation report describes limitations.",
                 "citations": [{"evidence_id": "file:reports/eval.md"}]},
                {"text": "The exact error rate was 0%.",
                 "citations": [{"evidence_id": "file:reports/eval.md", "start_line": 99, "end_line": 99}]},
            ],
        })])

    with repo_transport() as transport, AgentRuntime(FunctionModel(reply)) as model:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Where are limitations described? Do we have an exact error rate?")

    assert answer.status == "answer"
    assert answer.coverage == "partial"
    assert "evaluation report" in answer.text
    assert "the exact error rate" in answer.text
    assert "0%" not in answer.text
    assert "unrequested repository details" not in answer.text
    assert [citation.source_url for citation in answer.citations] == [
        SNAPSHOT.file_url("reports/eval.md", line=1),
    ]


@pytest.mark.parametrize(("question", "control", "status", "explanation"), [
    ("Which license does this repository use?", "Licensing", "FAIL", "No conventional license file was found."),
    ("how about the ai transparency", "AI Transparency", "UNKNOWN", "An in-scope file could not be read."),
    ("how about the security?", "Security", "FAIL", "No SECURITY.md file was found."),
])
def test_chat_answers_direct_control_questions_from_the_saved_finding(question, control, status, explanation):
    def unexpected_model():
        pytest.fail("A direct question about a saved finding does not need the model.")

    report = AssessmentResult(SNAPSHOT, (ControlResult(control, "Criterion", Finding(status, explanation)),), ())
    with repo_transport() as transport:
        answer = ask(None, EvidenceTools(GitHubClient(transport), SNAPSHOT), question,
                     report=report, open_model=unexpected_model)

    assert answer.text == f"{control} · {status}\n{explanation}"
    assert answer.findings[0].control == control


def test_chat_reads_targeted_source_for_an_ordinary_slash_term():
    def reply(messages, info):
        output = info.output_tools[0].name
        if not info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output, {"accepted": [0]})])
        tools_used = {part.tool_name for message in messages for part in message.parts
                      if isinstance(part, ToolReturnPart)}
        if "find_source_files" not in tools_used:
            return ModelResponse(parts=[ToolCallPart("find_source_files", {"query": "device"})])
        if "read_source" not in tools_used:
            return ModelResponse(parts=[ToolCallPart("read_source", {"path": "src/device.py"})])
        return ModelResponse(parts=[ToolCallPart(output, {
            "status": "answer",
            "claims": [{"text": "The code defaults to CPU.",
                        "citations": [{"evidence_id": "source:src/device.py:1", "start_line": 1, "end_line": 1}]}],
        })])

    with repo_transport(extra_documents={"src/device.py": 'device = "cpu"'}) as transport:
        with AgentRuntime(FunctionModel(reply)) as model:
            tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
            answer = ask(model, tools, "What does the implementation say about CPU/GPU selection?")

    assert answer.text == "The code defaults to CPU."
    assert answer.citations[0].source_url == SNAPSHOT.file_url("src/device.py", line=1)
    assert [event.tool for event in tools.activity] == ["find_source_files", "read_source"]


def test_chat_does_not_fetch_a_different_explicit_repository():
    def unexpected_request(messages, info):
        raise AssertionError("The model should not run for an explicit repository mismatch.")

    with repo_transport() as transport, AgentRuntime(FunctionModel(unexpected_request)) as model:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "How does https://github.com/example/other report vulnerabilities?")
    assert answer.status == "out_of_scope"
    assert "example/other" in answer.text
    assert not tools.activity


@pytest.mark.parametrize("truncated", [False, True], ids=["invalid-draft", "truncated-draft"])
def test_chat_uses_one_tool_free_recovery_after_an_invalid_draft(truncated):
    from pydantic_ai.messages import TextPart

    phases = []
    def reply(messages, info):
        output = info.output_tools[0].name
        if info.function_tools:
            assert info.model_settings["max_tokens"] == 4096
            if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                return ModelResponse(parts=[ToolCallPart("read_document", {"path": "reports/eval.md"})])
            if truncated:
                raise OutputTokenLimitExceeded("The draft reached its output limit.")
            return ModelResponse(parts=[TextPart("Unstructured response")])
        assert info.model_settings["max_tokens"] == 8192
        if "status" in info.output_tools[0].parameters_json_schema["properties"]:
            phases.append("recovery")
            return ModelResponse(parts=[ToolCallPart(output, {
                "status": "answer",
                "claims": [{"text": "The report contains limitations.",
                            "citations": [{"evidence_id": "file:reports/eval.md", "start_line": 1, "end_line": 1}]}],
            })])
        phases.append("verification")
        return ModelResponse(parts=[ToolCallPart(output, {"accepted": [0]})])

    with repo_transport() as transport, AgentRuntime(FunctionModel(reply)) as model:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Where are the limitations listed?")
    assert phases == ["recovery", "verification"]
    assert answer.citations[0].source_url == SNAPSHOT.file_url("reports/eval.md", line=1)


def test_chat_keeps_a_verified_excerpt_when_a_claim_overstates_the_evidence():
    def reply(messages, info):
        output = info.output_tools[0].name
        if not info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output, {
                "accepted": [], "excerpt_only": [0], "unanswered": ["the exact error rate"],
            })])
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart("read_document", {"path": "reports/eval.md"})])
        return ModelResponse(parts=[ToolCallPart(output, {
            "status": "answer", "claims": [{
                "text": "No error rate exists anywhere in the repository, but the report lists limitations.",
                "citations": [{"evidence_id": "file:reports/eval.md"}],
            }],
        })])

    with repo_transport() as transport, AgentRuntime(FunctionModel(reply)) as model:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "What was the error rate? What limitations are described?")
    assert answer.coverage == "partial"
    assert "Limitations are documented here." in answer.text
    assert "the exact error rate" in answer.text
    assert "anywhere" not in answer.text
