import json

import pytest
from pydantic_ai.exceptions import OutputTokenLimitExceeded
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance import evidence_tools
from thndr_compliance.agent import run_assessment
from thndr_compliance.chat import ask
from thndr_compliance.evidence_tools import EvidenceReference, EvidenceTools
from thndr_compliance.github import GitHubClient
from thndr_compliance.runtime import AgentRuntime, GatewayError
from thndr_compliance.timing import AssessmentPaused, TurnBudget


@pytest.mark.parametrize(("identity", "name", "terms", "blocker", "expected"), [
    ("MIT", None, "Permission is hereby granted to use and distribute the software.", None, "PASS"),
    ("Apache-2.0", None, "Each contributor grants a copyright license for the Work.", None, "PASS"),
    ("other", "Example Source License", "Source code may be distributed for noncommercial use.", None, "FAIL"),
    ("MIT", None, "Commercial use of the software is prohibited.", "terms", "FAIL"),
    ("other", "Example Model License", "The license applies solely to model checkpoints.", "scope", "FAIL"),
])
def test_license_text_supplies_the_canonical_finding(identity, name, terms, blocker, expected):
    requests = []
    title = name or {"MIT": "MIT License", "Apache-2.0": "Apache License, Version 2.0"}[identity]

    def reply(messages, info):
        output = info.output_tools[0]
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output.name, {})])
        if "text" in output.parameters_json_schema["properties"]:
            raise OutputTokenLimitExceeded("Could not phrase the saved finding.")
        context = json.loads(next(part.content for message in messages for part in message.parts
                                  if isinstance(part, UserPromptPart)))
        assert terms in context["source"]["text"]
        requests.append(output.name)
        if "identity" in output.parameters_json_schema["properties"]:
            references = [{"evidence_id": context["source"]["evidence_id"], "start_line": line, "end_line": line}
                          for line in (1, 2)]
            result = {"identity": identity, "name": name, "citations": references}
        else:
            result = {"accepted": False, "blocker": blocker} if blocker else {"accepted": True}
        return ModelResponse(parts=[ToolCallPart(output.name, result)])

    with repo_transport(objective=True, license_spdx="NOASSERTION", documents={"LICENSE": f"{title}\n{terms}"}) as transport:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        with AgentRuntime(FunctionModel(reply)) as model:
            result = run_assessment(github, SNAPSHOT, model, tools=tools)
            direct = ask(model, EvidenceTools(github, SNAPSHOT), "Which license does this repository use?")
        finding = result.controls[1].finding
        def offline_model():
            raise GatewayError("The model API is unavailable.")

        saved = ask(None, tools, "Which license does this repository use?", report=result, open_model=offline_model)
        assert run_assessment(github, SNAPSHOT, tools=tools, resume=True).controls[1].finding == finding

    assert finding.status == expected
    assert len(requests) == 4
    assert saved.text == direct.text == f"Licensing · {expected}\n{finding.explanation}"
    assert saved.citations == direct.citations == finding.citations
    if not blocker:
        assert (name or identity) in finding.explanation
        assert [citation.source_url for citation in finding.citations] == [SNAPSHOT.file_url("LICENSE", line=line)
                                                                           for line in (1, 2)]
    else:
        assert not finding.citations
        expected_blocker = "source code" if blocker == "scope" else "terms"
        assert expected_blocker in finding.explanation


def test_empty_license_fails_without_a_model():
    with repo_transport(objective=True, license_spdx="NOASSERTION", documents={"LICENSE": " \n"}) as transport:
        finding = run_assessment(GitHubClient(transport), SNAPSHOT).controls[1].finding
    assert finding.status == "FAIL"
    assert finding.source_url == SNAPSHOT.file_url("LICENSE")


def test_unreadable_license_is_retried_at_the_same_commit(monkeypatch):
    from thndr_compliance.github import GitHubError

    license_text = "Example Research License\nThe software may be distributed for research use only."

    def reply(messages, info):
        output = info.output_tools[0]
        if "identity" in output.parameters_json_schema["properties"]:
            result = {"identity": "other", "name": "Example Research License", "citations": [
                {"evidence_id": "file:LICENSE", "start_line": 1, "end_line": 2},
            ]}
        else:
            result = {"accepted": True}
        return ModelResponse(parts=[ToolCallPart(output.name, result)])

    with repo_transport(objective=True, license_spdx="NOASSERTION", documents={"LICENSE": license_text}) as transport:
        github = GitHubClient(transport)
        get_file = github.get_file
        attempts = []

        def flaky_file(snapshot, path):
            if path == "LICENSE":
                attempts.append(snapshot.commit_sha)
                if len(attempts) == 1:
                    raise GitHubError("GitHub did not respond in time.")
            return get_file(snapshot, path)

        monkeypatch.setattr(github, "get_file", flaky_file)
        tools = EvidenceTools(github, SNAPSHOT)
        with AgentRuntime(FunctionModel(reply)) as model:
            blocked = run_assessment(github, SNAPSHOT, model, tools=tools).controls[1].finding
            retried = run_assessment(github, SNAPSHOT, model, tools=tools).controls[1].finding

    assert attempts == [SNAPSHOT.commit_sha, SNAPSHOT.commit_sha]
    assert blocked.status == "UNKNOWN" and blocked.retrieval_failed and "LICENSE" in blocked.explanation
    assert retried.status == "FAIL" and retried.citations[0].quote == license_text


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


def test_assessment_finishes_required_files_after_the_agent_stops():
    docs = {f"docs/model-overview-{index}.md": "Details coming soon." for index in range(18)}

    def reply(messages, info):
        output = info.output_tools[0].name
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output, {"ai_transparency": list(docs)})])
        return ModelResponse(parts=[ToolCallPart(output, {
            "model_documentation": {"status": "FAIL"}, "ai_transparency": {"status": "FAIL"},
        })])

    with repo_transport(objective=True, documents={
        "README.md": "Install the library.", "docs/unrelated.md": "Setup notes.", **docs,
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        result = run_assessment(github, SNAPSHOT, model, tools=tools)

    for control in result.controls[2:4]:
        assert control.finding.status == "FAIL"
        assert control.finding.coverage.complete
    assert result.controls[2].finding.coverage.reviewed == ("README.md",)
    assert set(result.controls[3].finding.coverage.reviewed) == {"README.md", *docs}
    assert "a specific intended use or a concrete limitation" in result.controls[3].finding.explanation
    assert tools.catalog.cached_document("docs/unrelated.md") is None


def test_assessment_links_to_the_pinned_tree_when_no_sources_qualify():
    def reply(messages, info):
        assert info.function_tools
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])

    with repo_transport(objective=True, documents={"docs/setup.md": "Install the package."}) as transport:
        with AgentRuntime(FunctionModel(reply)) as model:
            result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    for control in result.controls[2:4]:
        assert control.finding.status == "FAIL"
        assert control.finding.coverage.complete
        assert control.finding.source_url == f"https://github.com/example/research/tree/{SNAPSHOT.commit_sha}"


@pytest.mark.parametrize(("path", "readme", "truncated", "statuses"), [
    ("scripts/check-model-limitations.ts", "# Demo", False, ("FAIL", "FAIL")),
    ("scripts/limitations.js", "# Demo", False, ("FAIL", "FAIL")),
    ("tools/model-card.ts", "# Demo", False, ("FAIL", "FAIL")),
    ("examples/demo.ipynb", "# Demo", False, ("FAIL", "FAIL")),
    ("examples/MODEL_CARD.ipynb", "# Demo", False, ("UNKNOWN", "UNKNOWN")),
    ("docs/demo.ipynb", "# Demo", False, ("FAIL", "FAIL")),
    ("examples/demo.ipynb", "[Limitations](examples/demo.ipynb)", False, ("FAIL", "UNKNOWN")),
    ("examples/limitations.pdf", "# Demo", False, ("FAIL", "UNKNOWN")),
    ("terms.pdf", "[A license informed by the model card that restricts uses](terms.pdf)", False, ("FAIL", "FAIL")),
    ("card.pdf", "[Speech Model Card (PDF)](card.pdf)", False, ("UNKNOWN", "UNKNOWN")),
    ("card.pdf", "[Model Card for the encoder](card.pdf)", False, ("UNKNOWN", "UNKNOWN")),
    ("examples/demo.ipynb", "# Demo", True, ("UNKNOWN", "UNKNOWN")),
    ("examples/demo.ipynb", "[Model Card](missing.md)", False, ("FAIL", "FAIL")),
])
def test_assessment_scopes_unsupported_sources_before_publishing_absence(path, readme, truncated, statuses):
    def reply(messages, info):
        decisions = {"ai_transparency": [path]} if info.function_tools else {
            "model_documentation": {"status": "FAIL"},
            "ai_transparency": {"status": "FAIL"},
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decisions)])

    with repo_transport(objective=True, truncated=truncated, documents={
        "README.md": readme, path: "unsupported",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    for control, status in zip(result.controls[2:4], statuses, strict=True):
        finding = control.finding
        assert finding.status == status
        assert finding.coverage.complete == (status == "FAIL")
        if status == "FAIL":
            assert finding.coverage.reviewed == ("README.md",)
        if status == "UNKNOWN":
            assert ("truncated" if truncated else path) in finding.explanation


@pytest.mark.parametrize(("readme", "complete"), [
    ("[PDF preview](artifacts/sample.pdf)", True),
    ("[Model card](artifacts/sample.pdf)", False),
    ("[Intended use][appendix]\n\n[appendix]: artifacts/sample.pdf", False),
])
def test_unsupported_document_scope_uses_disclosure_links(readme, complete):
    pdf = "artifacts/sample.pdf"
    with repo_transport(documents={"README.md": readme, pdf: "PDF bytes"}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        tools.read_document("README.md")
        coverage = tools.review_coverage()
        assert coverage.complete == complete
        assert coverage.outside_scope == ((pdf,) if complete else ())


@pytest.mark.parametrize("target", ["references/model-overview.md", "docs/model-overview"])
def test_assessment_filters_all_paths_without_fetching_documents(target):
    def reply(messages, info):
        if not info.function_tools:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
                "model_documentation": {"status": "FAIL"}, "ai_transparency": {"status": "FAIL"},
            })])
        results = [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not results:
            return ModelResponse(parts=[ToolCallPart("list_repository_files", {"query": "docs"})])
        if len(results) == 1:
            assert results[0]["next_offset"] == 40
            return ModelResponse(parts=[ToolCallPart("list_repository_files", {"query": "docs", "offset": 40})])
        if len(results) == 2:
            assert "docs/040.md" in results[1]["paths"]
            return ModelResponse(parts=[ToolCallPart("list_repository_files", {"query": "model-overview"})])
        assert target in results[2]["paths"]
        assert tools.catalog.cached_document(target) is None
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"ai_transparency": [target]})])

    with repo_transport(objective=True, documents={
        "README.md": "# Demo",
        **{f"docs/{index:03d}.md": "Setup instructions." for index in range(110)},
        target: "Model limitations include clipped audio.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        result = run_assessment(github, SNAPSHOT, model, tools=tools)

    assert tools.catalog.coverage().read == ("README.md", target)
    assert target in result.controls[3].finding.coverage.reviewed
    assert result.controls[3].finding.coverage.complete


def test_assessment_publishes_five_controls_with_verified_document_evidence():
    def reply(messages, info):
        output = info.output_tools[0].name
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output, {"ai_transparency": ["docs/other-evidence.md"]})])
        if "accepted" in info.output_tools[0].parameters_json_schema["properties"]:
            return ModelResponse(parts=[ToolCallPart(output, {
                "accepted": ["model_documentation", "ai_transparency"],
            })])
        def cite(line, kind):
            return {"evidence_id": "file:models/model_card.md",
                    "start_line": line, "end_line": line, "kind": kind}
        return ModelResponse(parts=[ToolCallPart(output, {
            "model_documentation": {"status": "PASS", "citations": [cite(1, "model_card")]},
            "ai_transparency": {"status": "PASS", "citations": [cite(2, "intended_use"), cite(3, "limitation")]},
        })])
    card = "A sequence-to-sequence model.\nUsed for speech transcription.\nAccuracy drops in noisy rooms."
    with repo_transport(objective=True, blocked_path="docs/other-evidence.md", documents={
        "README.md": "# Demo", "models/model_card.md": card, "docs/other-evidence.md": "Unreadable evidence.",
    }) as transport:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        with AgentRuntime(FunctionModel(reply)) as model:
            result = run_assessment(github, SNAPSHOT, model, tools=tools)
        retried = run_assessment(github, SNAPSHOT, tools=tools, resume=True)

    assert [finding.status for _, _, finding in result.controls] == ["PASS", "PASS", "PASS", "PASS", "FAIL"]
    assert result.controls[2][2].source_url == SNAPSHOT.file_url("models/model_card.md", line=1)
    assert result.controls[3][2].citations[1].quote == "Accuracy drops in noisy rooms."
    assert "models/model_card.md" in result.controls[2].finding.coverage.reviewed
    assert not result.controls[2].finding.coverage.unavailable
    assert result.controls[3].finding.coverage.unavailable[0][0] == "docs/other-evidence.md"
    assert retried.controls[2:4] == result.controls[2:4]


def test_assessment_combines_citations_from_different_batches(monkeypatch):
    monkeypatch.setattr(evidence_tools, "EVIDENCE_BUDGET", 48)
    reviewed = []

    def reply(messages, info):
        output = info.output_tools[0]
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output.name, {"ai_transparency": ["docs/model-overview.md"]})])
        context = json.loads(next(part.content for message in messages for part in message.parts
                                  if isinstance(part, UserPromptPart)))
        if "accepted" in output.parameters_json_schema["properties"]:
            assert {item["kind"] for item in context["checks"]["ai_transparency"]["citations"]} == {
                "intended_use", "limitation",
            }
            return ModelResponse(parts=[ToolCallPart(output.name, {"accepted": ["ai_transparency"]})])
        sources = context["sources"]
        reviewed.append(tuple(source["path"] for source in sources))
        kinds = {"docs/model-overview.md": "intended_use", "limitations.md": "limitation"}
        citations = [
            {"evidence_id": source["evidence_id"], "start_line": source["start_line"],
             "end_line": source["start_line"], "kind": kinds[source["path"]]}
            for source in sources if source["path"] in kinds
        ]
        return ModelResponse(parts=[ToolCallPart(output.name, {
            key: {"status": "FAIL", "citations": citations if key == "ai_transparency" else []}
            for key in context["review_paths"]
        })])

    with repo_transport(objective=True, documents={
        "README.md": "A speech model.", "docs/model-overview.md": "Intended for automatic speech recognition.",
        "limitations.md": "This model performs poorly in noisy rooms.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert set(reviewed) == {("README.md",), ("docs/model-overview.md",), ("limitations.md",)}
    assert result.controls[2].finding.status == "FAIL"
    finding = result.controls[3].finding
    assert finding.status == "PASS"
    assert [citation.source_url for citation in finding.citations] == [
        SNAPSHOT.file_url("docs/model-overview.md", line=1), SNAPSHOT.file_url("limitations.md", line=1),
    ]


def test_assessment_retry_resumes_the_unreviewed_ranges(monkeypatch):
    monkeypatch.setattr(evidence_tools, "EVIDENCE_BUDGET", 24)
    turn = TurnBudget("assessment", 600)
    reviewed = []

    def reply(messages, info):
        output = info.output_tools[0].name
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output, {})])
        context = json.loads(next(part.content for message in messages for part in message.parts
                                  if isinstance(part, UserPromptPart)))
        assert all(set(source["controls"]) == {"model_documentation", "ai_transparency"}
                   for source in context["sources"])
        reviewed.extend(source["start_line"] for source in context["sources"])
        if len(reviewed) == 1:
            turn.started -= 601
        return ModelResponse(parts=[ToolCallPart(output, {
            key: {"status": "FAIL"} for key in context["review_paths"]
        })])

    with repo_transport(objective=True, documents={
        "README.md": "Install the package.\nRun the tutorial.\nSet up the client.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        with pytest.raises(AssessmentPaused):
            run_assessment(github, SNAPSHOT, model, tools=tools, turn=turn)
        assert reviewed == [1]
        completed = run_assessment(github, SNAPSHOT, model, tools=tools, resume=True)
        assert reviewed == [1, 2, 3]
        run_assessment(github, SNAPSHOT, model, tools=tools)

    assert reviewed == [1, 2, 3, 1, 2, 3]
    for control in completed.controls[2:4]:
        assert control.finding.status == "FAIL"
        assert control.finding.coverage.complete
        assert control.finding.coverage.reviewed == ("README.md",)


def test_assessment_reviews_a_cached_file_for_a_newly_relevant_control(monkeypatch):
    monkeypatch.setattr(evidence_tools, "EVIDENCE_BUDGET", 55)
    model_path = "docs/model.md"
    overview = "docs/overview.md"
    guide = "docs/guide.md"
    reviewed_for = []

    def reply(messages, info):
        output = info.output_tools[0]
        if info.function_tools:
            selection = {"model_documentation": [model_path], "ai_transparency": [guide, overview]}
            return ModelResponse(parts=[ToolCallPart(output.name, selection)])

        context = json.loads(next(part.content for message in messages for part in message.parts
                                  if isinstance(part, UserPromptPart)))
        if "accepted" in output.parameters_json_schema["properties"]:
            return ModelResponse(parts=[ToolCallPart(output.name, {"accepted": ["ai_transparency"]})])

        decisions = {}
        for control, paths in context["review_paths"].items():
            decisions[control] = {"status": "FAIL"}
            if model_path not in paths:
                continue
            reviewed_for.append(control)
            if control == "ai_transparency":
                model_source = next(source for source in context["sources"] if source["path"] == model_path)
                decisions[control] = {"status": "PASS", "citations": [
                    {"evidence_id": model_source["evidence_id"], "start_line": line, "end_line": line, "kind": kind}
                    for line, kind in [(1, "intended_use"), (2, "limitation")]
                ]}
        return ModelResponse(parts=[ToolCallPart(output.name, decisions)])

    with repo_transport(objective=True, documents={
        "README.md": "# Demo\nInstallation instructions only.",
        model_path: "For speech transcription.\nPoor for noisy recordings.",
        guide: "Basic guidance for installing packages.",
        overview: "The [Model Card](model.md) has details.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        downloads = []
        transport.event_hooks["request"].append(lambda request: downloads.append(request.url.path))
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    finding = result.controls[3].finding
    assert reviewed_for == ["model_documentation", "ai_transparency"]
    assert finding.status == "PASS"
    assert model_path in finding.coverage.reviewed
    assert [citation.source_url for citation in finding.citations] == [
        SNAPSHOT.file_url(model_path, line=1), SNAPSHOT.file_url(model_path, line=2),
    ]
    assert downloads.count(f"/repos/{SNAPSHOT.repository.full_name}/contents/{model_path}") == 1


def test_assessment_recovery_reads_a_discovered_model_card():
    def reply(messages, info):
        output = info.output_tools[0]
        if "accepted" in output.parameters_json_schema["properties"]:
            return ModelResponse(parts=[ToolCallPart(output.name, {"accepted": ["model_documentation"]})])
        if info.function_tools:
            if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                return ModelResponse(parts=[ToolCallPart("list_repository_files", {})])
            return ModelResponse(parts=[ToolCallPart(output.name, {})])
        prompt = next(part.content for message in messages for part in message.parts
                      if isinstance(part, UserPromptPart))
        context = json.loads(prompt)
        assert [source["evidence_id"] for source in context["sources"]] == ["file:README.md", "file:model-card.md"]
        return ModelResponse(parts=[ToolCallPart(output.name, {
            "model_documentation": {"status": "PASS", "citations": [{
                "evidence_id": "file:model-card.md", "start_line": 1, "end_line": 1, "kind": "model_card",
            }]},
            "ai_transparency": {"status": "FAIL"},
        })])

    with repo_transport(objective=True, truncated=True, documents={
        "README.md": "# Demo", "model-card.md": "A sequence-to-sequence model for speech recognition.",
        "CHANGELOG.md": "Initial release.", "docs/guide.md": "Install the package.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert result.controls[2].finding.coverage.reviewed == ("README.md", "model-card.md")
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


def test_batch_retries_a_pass_without_its_required_citations():
    attempts = []

    def reply(messages, info):
        output = info.output_tools[0].name
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart(output, {})])
        context = json.loads(next(part.content for message in messages for part in message.parts
                                  if isinstance(part, UserPromptPart)))
        attempts.append(context.get("retry_reason"))
        return ModelResponse(parts=[ToolCallPart(output, {
            "model_documentation": {"status": "PASS" if len(attempts) == 1 else "FAIL"},
            "ai_transparency": {"status": "FAIL"},
        })])

    with repo_transport(objective=True, documents={"README.md": "Install the package."}) as transport:
        with AgentRuntime(FunctionModel(reply)) as model:
            result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    assert len(attempts) == 2 and attempts[0] is None
    assert "required citations" in attempts[1]
    assert [control.finding.status for control in result.controls[2:4]] == ["FAIL", "FAIL"]


def test_assessment_recovers_truncated_draft_without_duplicate_evidence():
    def reply(messages, info):
        output = info.output_tools[0]
        if "accepted" in output.parameters_json_schema["properties"]:
            assert info.model_settings["max_tokens"] == 8192
            return ModelResponse(parts=[ToolCallPart(output.name, {"accepted": ["model_documentation"]})])

        if info.function_tools:
            assert info.model_settings["max_tokens"] == 8192
            raise OutputTokenLimitExceeded("An incomplete provider response")

        assert info.model_settings["max_tokens"] == 8192
        prompt = next(part.content for message in messages for part in message.parts
                      if isinstance(part, UserPromptPart))
        context = json.loads(prompt)
        assert set(context["review_paths"]) == {"model_documentation", "ai_transparency"}
        assert "facts" not in context and "shared_findings" not in context
        assert [source["evidence_id"] for source in context["sources"]] == ["file:README.md", "file:model-card.md"]
        return ModelResponse(parts=[ToolCallPart(output.name, {
            "model_documentation": {"status": "PASS", "citations": [{
                "evidence_id": "file:model-card.md", "start_line": 1, "end_line": 1, "kind": "model_card",
            }]},
            "ai_transparency": {"status": "FAIL"},
        })])

    with repo_transport(objective=True, documents={
        "README.md": "# Demo", "model-card.md": "A sequence-to-sequence model for speech recognition.",
        "docs/usage.md": "Installation instructions.", "docs/guide.md": "Package setup.",
        "CHANGELOG.md": "Initial release.",
    }) as transport, AgentRuntime(FunctionModel(reply)) as model:
        result = run_assessment(GitHubClient(transport), SNAPSHOT, model)

    finding = result.controls[2][2]
    assert finding.status == "PASS"
    assert finding.source_url == SNAPSHOT.file_url("model-card.md", line=1)


@pytest.mark.parametrize("truncated_phase", ["discovery", "batch", "verification"])
def test_assessment_reports_persistent_truncation(truncated_phase):
    def reply(messages, info):
        output = info.output_tools[0]
        if "accepted" in output.parameters_json_schema["properties"]:
            if truncated_phase == "verification":
                raise OutputTokenLimitExceeded("An incomplete provider response")
            return ModelResponse(parts=[ToolCallPart(output.name, {"accepted": ["model_documentation"]})])
        if info.function_tools:
            if truncated_phase == "discovery":
                raise OutputTokenLimitExceeded("An incomplete provider response")
            return ModelResponse(parts=[ToolCallPart(output.name, {})])
        if truncated_phase == "batch":
            raise OutputTokenLimitExceeded("An incomplete provider response")
        def cite(line, kind):
            return {"evidence_id": "file:model-card.md", "start_line": line, "end_line": line, "kind": kind}

        decisions = {"model_documentation": {"status": "PASS", "citations": [cite(1, "model_card")]},
                     "ai_transparency": {"status": "FAIL"}}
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
    if truncated_phase == "discovery":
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
