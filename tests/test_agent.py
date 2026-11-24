import json

from test_evidence import SNAPSHOT, repo_transport

from thndr_compliance.agent import run_assessment
from thndr_compliance.github import GitHubClient
from thndr_compliance.llm import GatewayError, ModelReply, ToolCall, ToolResult


class ScriptedModel:
    model = "test"

    def __init__(self, replies):
        self._replies = iter(replies)
        self.requests = []

    def complete(self, messages, *, tools=(), required_tool=None):
        self.requests.append((tuple(messages), tuple(tools), required_tool))
        reply = next(self._replies)
        if isinstance(reply, GatewayError):
            raise reply
        return reply


def call(name, arguments=None):
    return ModelReply("", (ToolCall(name, name, json.dumps(arguments or {})),))


def test_assessment_preserves_objective_statuses_and_validates_document_citations():
    model = ScriptedModel([
        call("check_repository_facts"),
        call("search_repository_evidence", {"query": "model card limitations transcription"}),
        ModelReply("", (
            ToolCall("card-read", "read_document", '{"path":"models/model_card.md"}'),
            ToolCall("use-read", "read_document", '{"path":"examples/inference.md"}'),
            ToolCall("limit-read", "read_document", '{"path":"reports/eval.md"}'),
        )),
        ModelReply(json.dumps({
            "documentation": {"status": "FAIL"},
            "model_documentation": {
                "status": "PASS", "explanation": "The repository contains a model card.",
                "citations": [{"kind": "model_card", "evidence_id": "file:models/model_card.md", "quote": "[Evaluation]"}],
            },
            "ai_transparency": {
                "status": "PASS", "explanation": "The intended use and limitation are documented.",
                "citations": [
                    {"kind": "intended_use", "evidence_id": "file:examples/inference.md", "quote": "Transcription examples."},
                    {"kind": "limitation", "evidence_id": "file:reports/eval.md", "quote": "Invented limitation."},
                ],
            },
        })),
        ModelReply("{}"),
    ])
    with repo_transport(objective=True) as transport:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    findings = {name: finding for name, _, finding in result.controls}
    assert findings["Documentation"].status == "PASS"
    assert findings["Licensing"].status == "PASS"
    assert findings["Model Documentation"].status == "PASS"
    assert findings["Model Documentation"].source_url.endswith("/models/model_card.md#L1")
    assert findings["AI Transparency"].status == "UNKNOWN"
    assert len(findings) == 5
    assert model.requests[0][2] == "check_repository_facts"
    assert any(isinstance(message, ToolResult) and message.call_id == "check_repository_facts"
               for message in model.requests[1][0])
    assert any(event.tool == "search_repository_evidence" and event.outcome == "ok"
               for event in result.activity)


def test_negative_judgment_cannot_use_search_results_as_complete_review():
    model = ScriptedModel([
        call("check_repository_facts"),
        call("search_repository_evidence", {"query": "transcription"}),
        ModelReply(json.dumps({
            key: {"status": "FAIL", "explanation": "Evidence is missing.", "citations": []}
            for key in ("model_documentation", "ai_transparency")
        })),
    ])
    with repo_transport(objective=True) as transport:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    semantic = [finding for name, _, finding in result.controls if name in {"Model Documentation", "AI Transparency"}]
    assert all(finding.status == "UNKNOWN" for finding in semantic)
    assert all("review" in finding.explanation for finding in semantic)


def test_gateway_failure_uses_objective_fallback():
    model = ScriptedModel([GatewayError("Gateway unavailable.")])
    with repo_transport(objective=True) as transport:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert result.activity[0].origin == "fallback"
    assert [finding.status for _, _, finding in result.controls] == [
        "PASS", "PASS", "UNKNOWN", "UNKNOWN", "FAIL",
    ]


def test_rejected_tool_and_complete_review_are_recorded():
    paths = (
        "README.md", "models/model_card.md", "docs/guide.md",
        "examples/inference.md", "reports/eval.md", "bench/testing.md",
    )
    model = ScriptedModel([
        call("check_repository_facts"),
        call("read_document", {"path": "../outside.md", "repository": "not/active"}),
        ModelReply("", tuple(
            ToolCall(str(index), "read_document", json.dumps({"path": path}))
            for index, path in enumerate(paths)
        )),
        ModelReply(json.dumps({
            "ai_transparency": {"status": "FAIL", "explanation": "No verified limitation.", "citations": []},
        })),
    ])

    with repo_transport(objective=True) as transport:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    findings = {name: finding for name, _, finding in result.controls}
    assert findings["AI Transparency"].status == "FAIL"
    assert any(event.outcome == "rejected" for event in result.activity)
    assert sum(event.outcome == "ok" for event in result.activity) == 7
