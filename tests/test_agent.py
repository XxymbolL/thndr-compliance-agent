import json

import pytest
from pydantic_ai.exceptions import OutputTokenLimitExceeded
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance import evidence_tools
from thndr_compliance.agent import run_assessment
from thndr_compliance.evidence_tools import EvidenceReference, EvidenceTools
from thndr_compliance.github import GitHubClient
from thndr_compliance.runtime import AgentRuntime


@pytest.mark.parametrize("budget", [4_000, 12])
def test_search_shares_only_citable_long_line_fragments(budget, monkeypatch):
    monkeypatch.setattr(evidence_tools, "EVIDENCE_BUDGET", budget)
    path = "README.md"
    line = "overview " * 210 + "quartznoise causes clipping."
    with repo_transport(documents={path: line}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        response = tools.search_documents("quartznoise", 1)
        citation = tools.citation(EvidenceReference(evidence_id="match:1"))
        coverage = tools.review_coverage()

    if budget == 12:
        assert response == {"matches": [], "truncated": True}
        assert citation is None
        assert not coverage.partial
        return
    [hit] = response["matches"]
    assert hit["evidence_id"] == "match:1"
    assert "quartznoise causes clipping." in hit["text"]
    assert citation.quote == hit["text"].removeprefix("1: ")
    assert citation.quote in line
    assert citation.source_url == SNAPSHOT.file_url(path, line=1)
    assert coverage.partial == (path,)
    assert not coverage.reviewed


def test_new_turn_resets_citable_sources_and_preserves_pinned_cache():
    path = "README.md"
    with repo_transport(documents={path: "Tool results stay local."}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        tools.read_document(path)
        reference = EvidenceReference(evidence_id=f"file:{path}", start_line=1, end_line=1)
        assert tools.citation(reference)
        cached = tools.catalog.cached_document(path)

        tools.begin_turn()
        assert tools.citation(reference) is None
        assert not tools.review_coverage().reviewed
        assert tools.catalog.cached_document(path) is cached
        tools.read_document(path)
        assert tools.citation(reference).quote == cached.text


@pytest.mark.parametrize(("path", "linked", "truncated", "complete"), [
    ("examples/demo.ipynb", False, False, True),
    ("examples/MODEL_CARD.ipynb", False, False, False),
    ("examples/intended-use.ipynb", False, False, False),
    ("docs/demo.ipynb", False, False, False),
    ("examples/demo.ipynb", True, False, False),
    ("examples/demo.ipynb", "reference", False, False),
    ("examples/limitations.pdf", False, False, False),
    ("examples/demo.ipynb", False, True, False),
])
def test_assessment_scopes_notebooks_before_publishing_absence(path, linked, truncated, complete):
    def reply(messages, info):
        output = info.output_tools[0]
        if "accepted" in output.parameters_json_schema["properties"]:
            assert complete
            return ModelResponse(parts=[ToolCallPart(output.name, {
                "accepted": ["model_documentation", "ai_transparency"],
            })])
        if info.function_tools and not any(isinstance(part, ToolReturnPart)
                                           for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart("read_document", {"path": doc})
                                        for doc in ("README.md", "docs/usage.md")])
        return ModelResponse(parts=[ToolCallPart(output.name, {
            "model_documentation": {"status": "FAIL"}, "ai_transparency": {"status": "FAIL"},
        })])

    guide = "Install the package."
    if linked == "reference":
        guide = f"See [the notebook][demo].\n\n[demo]: ../{path}"
    elif linked:
        guide = f"See [the notebook](../{path})."
    with repo_transport(objective=True, truncated=truncated, documents={
        "README.md": "A parser library.", "docs/usage.md": guide, path: "unsupported",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert result.coverage.complete == complete
    assert [finding.status for _, _, finding in result.controls[2:4]] == (
        ["FAIL", "FAIL"] if complete else ["UNKNOWN", "UNKNOWN"]
    )
    if complete:
        assert ("Outside document review scope", (path,)) in result.coverage.sections()
        assert not result.coverage.covers_all_documents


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
                prompt = next(part.content for message in messages for part in message.parts
                              if isinstance(part, UserPromptPart))
                context = json.loads(prompt)
                assert context["complete_review"] is True
                assert tuple(context["reviewed_documents"]) == ("README.md", "docs/usage.md")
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
            **({} if complete else {"docs/notes.md": "Release notes."}),
        }) as transport, AgentRuntime(FunctionModel(reply)) as model:
            return run_assessment(GitHubClient(transport), SNAPSHOT, model)

    incomplete = verify(False)
    assert not incomplete.coverage.complete
    assert [finding.status for _, _, finding in incomplete.controls[2:4]] == ["UNKNOWN", "UNKNOWN"]
    complete = verify(True)
    assert complete.coverage.complete
    assert [finding.status for _, _, finding in complete.controls[2:4]] == ["FAIL", "UNKNOWN"]


def test_assessment_recovery_reads_the_last_candidate_before_deciding():
    def reply(messages, info):
        output = info.output_tools[0]
        if "accepted" in output.parameters_json_schema["properties"]:
            return ModelResponse(parts=[ToolCallPart(output.name, {
                "accepted": ["model_documentation", "ai_transparency"],
            })])
        if info.function_tools:
            if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                return ModelResponse(parts=[ToolCallPart("read_document", {"path": "README.md"})])
            status = "UNKNOWN"
        else:
            prompt = next(part.content for message in messages for part in message.parts
                          if isinstance(part, UserPromptPart))
            context = json.loads(prompt)
            assert context["complete_review"] is True
            assert [source["evidence_id"] for source in context["sources"]] == [
                "file:README.md", "file:CHANGELOG.md",
            ]
            assert "1: Initial release." in context["sources"][1]["text"]
            status = "FAIL"
        return ModelResponse(parts=[ToolCallPart(output.name, {
            "model_documentation": {"status": status}, "ai_transparency": {"status": status},
        })])

    with repo_transport(objective=True, documents={
        "README.md": "A parser library.", "CHANGELOG.md": "Initial release.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert result.coverage.complete
    assert [finding.status for _, _, finding in result.controls[2:4]] == ["FAIL", "FAIL"]


def test_assessment_recovery_reads_a_discovered_model_card():
    def reply(messages, info):
        output = info.output_tools[0]
        if "accepted" in output.parameters_json_schema["properties"]:
            return ModelResponse(parts=[ToolCallPart(output.name, {"accepted": ["model_documentation"]})])
        if info.function_tools:
            if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                return ModelResponse(parts=[ToolCallPart("list_candidate_documents", {})])
            return ModelResponse(parts=[ToolCallPart(output.name, {})])
        prompt = next(part.content for message in messages for part in message.parts
                      if isinstance(part, UserPromptPart))
        context = json.loads(prompt)
        assert context["complete_review"] is False
        assert [source["evidence_id"] for source in context["sources"]] == ["file:model-card.md"]
        return ModelResponse(parts=[ToolCallPart(output.name, {
            "model_documentation": {"status": "PASS", "citations": [{
                "evidence_id": "file:model-card.md", "start_line": 1, "end_line": 1, "kind": "model_card",
            }]},
        })])

    with repo_transport(objective=True, truncated=True, documents={
        "README.md": "# Demo", "model-card.md": "A sequence-to-sequence model for speech recognition.",
        "CHANGELOG.md": "Initial release.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert result.coverage.reviewed == ("model-card.md",)
    assert result.controls[2][2].status == "PASS"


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


def test_assessment_recovers_truncated_draft_without_duplicate_evidence():
    def reply(messages, info):
        output = info.output_tools[0]
        if "accepted" in output.parameters_json_schema["properties"]:
            assert info.model_settings["max_tokens"] == 8192
            return ModelResponse(parts=[ToolCallPart(output.name, {"accepted": ["model_documentation"]})])

        if info.function_tools:
            assert info.model_settings["max_tokens"] == 4096
            completed = {part.tool_name for message in messages for part in message.parts
                         if isinstance(part, ToolReturnPart)}
            if "search_repository_evidence" not in completed:
                return ModelResponse(parts=[
                    ToolCallPart("search_repository_evidence", {"query": "speech recognition"}),
                ])
            if "read_document" not in completed:
                return ModelResponse(parts=[ToolCallPart("read_document", {"path": "model-card.md"})])
            raise OutputTokenLimitExceeded("An incomplete provider response")

        assert info.model_settings["max_tokens"] == 8192
        prompt = next(part.content for message in messages for part in message.parts
                      if isinstance(part, UserPromptPart))
        context = json.loads(prompt)
        assert context["complete_review"] is False
        assert context["unresolved"] == ["model_documentation", "ai_transparency"]
        assert "facts" not in context and "shared_findings" not in context
        assert [source["evidence_id"] for source in context["sources"]] == ["file:model-card.md"]
        return ModelResponse(parts=[ToolCallPart(output.name, {
            "model_documentation": {"status": "PASS", "citations": [{
                "evidence_id": "file:model-card.md", "start_line": 1, "end_line": 1, "kind": "model_card",
            }]},
            "ai_transparency": {"status": "UNKNOWN"},
        })])

    with repo_transport(objective=True, documents={
        "README.md": "# Demo", "model-card.md": "A sequence-to-sequence model for speech recognition.",
        "docs/usage.md": "Installation instructions.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    finding = result.controls[2][2]
    assert finding.status == "PASS"
    assert finding.source_url == SNAPSHOT.file_url("model-card.md", line=1)


@pytest.mark.parametrize("truncated_phase", ["drafting", "recovery", "verification"])
def test_assessment_reports_persistent_truncation(truncated_phase):
    def reply(messages, info):
        output = info.output_tools[0]
        if "accepted" in output.parameters_json_schema["properties"]:
            if truncated_phase == "verification":
                raise OutputTokenLimitExceeded("An incomplete provider response")
            return ModelResponse(parts=[ToolCallPart(output.name, {"accepted": ["model_documentation"]})])
        if not info.function_tools or truncated_phase == "drafting":
            raise OutputTokenLimitExceeded("An incomplete provider response")
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart("read_document", {"path": "model-card.md"})])
        def cite(line, kind):
            return {"evidence_id": "file:model-card.md", "start_line": line, "end_line": line, "kind": kind}

        decisions = {"model_documentation": {"status": "PASS", "citations": [cite(1, "model_card")]}}
        if truncated_phase == "verification":
            decisions["ai_transparency"] = {
                "status": "PASS", "citations": [cite(2, "intended_use"), cite(3, "limitation")],
            }
        return ModelResponse(parts=[ToolCallPart(output.name, decisions)])

    with repo_transport(objective=True, documents={
        "README.md": "# Demo",
        "model-card.md": "An encoder-decoder model for speech recognition.\n"
                         "Intended for speech transcription.\nAccuracy drops in noisy rooms.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    objective = (*result.controls[:2], result.controls[-1])
    assert [finding.status for _, _, finding in objective] == ["PASS", "PASS", "FAIL"]
    card, transparency = (finding for _, _, finding in result.controls[2:4])
    if truncated_phase == "recovery":
        assert card.status == "PASS"
    else:
        assert card.status == "UNKNOWN"
        assert card.reason == "output_truncated"
        assert "output token limit" in card.explanation
    assert transparency.status == "UNKNOWN"
    assert transparency.reason == "output_truncated"
    assert "output token limit" in transparency.explanation


@pytest.mark.parametrize(("text", "line_range", "supported"), [
    ("Model Card\n----------\nA model for speech recognition.", (3, 3), True),
    ("## Model Card\nA model for speech recognition.", (2, 2), True),
    ("Model Card\n----------", (1, 2), False),
    ("Model Card\n----------\n\nOther Notes\n-----------\nUnrelated text.", (6, 6), False),
    ("Model Card\n----------\n```\nA model for speech recognition.\n```", (4, 4), False),
])
def test_readme_model_card_citations_stay_within_the_section(text, line_range, supported):
    with repo_transport(documents={"README.md": text}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        tools.read_document("README.md")
        reference = EvidenceReference(evidence_id="file:README.md", start_line=line_range[0], end_line=line_range[1])
        citation = tools.citation(reference, kind="model_card")
    assert (citation is not None) == supported
