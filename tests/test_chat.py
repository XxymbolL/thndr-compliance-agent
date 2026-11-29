import json

import pytest
from pydantic_ai.exceptions import OutputTokenLimitExceeded
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance.assessment import AssessmentResult, ControlResult, Finding
from thndr_compliance.evidence_tools import EvidenceTools
from thndr_compliance.chat import ChatTurn, ask
from thndr_compliance.github import GitHubClient, Repository, RepositorySnapshot
from thndr_compliance.runtime import AgentRuntime, GatewayError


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
        raise GatewayError("The model API is unavailable.")

    report = AssessmentResult(SNAPSHOT, (ControlResult(control, "Criterion", Finding(status, explanation)),), ())
    with repo_transport() as transport:
        answer = ask(None, EvidenceTools(GitHubClient(transport), SNAPSHOT), question,
                     report=report, open_model=unexpected_model)

    assert answer.text == f"{control} · {status}\n{explanation}"
    assert answer.findings[0].control == control


@pytest.mark.parametrize(("repository", "question", "verdict", "approved"), [
    (SNAPSHOT.repository, "Is there really no model card?", "FAIL", True),
    (Repository("another", "project"), "Did you find anything qualifying as a model card?", "UNKNOWN", True),
    (Repository("another", "project"), "Does that repo have a model card?", "UNKNOWN", False),
])
def test_chat_explains_canonical_findings_and_keeps_their_verdicts(repository, question, verdict, approved):
    snapshot = RepositorySnapshot(repository, SNAPSHOT.default_branch, SNAPSHOT.commit_sha)
    source_url = snapshot.file_url("README.md")
    explanation = "No qualifying model card found." if verdict == "FAIL" else "A necessary file could not be read."
    wording = "I found no qualifying model card in the reviewed files." if verdict == "FAIL" else (
        "I couldn't determine whether it has a model card because a necessary file was unreadable."
    )
    finding = Finding(verdict, explanation, source_url=source_url)
    report = AssessmentResult(snapshot, (ControlResult("Model Documentation", "Criterion", finding),), ())

    def reply(messages, info):
        output = info.output_tools[0]
        fields = output.parameters_json_schema["properties"]
        if "status" in fields:
            result = {"status": "check_controls", "requested_controls": ["Model Documentation"]}
        elif "text" in fields:
            result = {"text": wording if approved else "Yes, the model card exists."}
        else:
            result = {"accepted": [0] if approved else []}
        return ModelResponse(parts=[ToolCallPart(output.name, result)])

    with repo_transport() as transport, AgentRuntime(FunctionModel(reply)) as model:
        answer = ask(model, EvidenceTools(GitHubClient(transport), snapshot), question, report=report)

    assert answer.text == (wording if approved else f"Model Documentation · {verdict}\n{explanation}")
    assert answer.findings[0].status == verdict
    assert answer.findings[0].source_url == source_url


@pytest.mark.parametrize("question", ["Hi!", "Thanks for the help."])
def test_social_chat_uses_no_repository_evidence(question):
    def reply(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"status": "social"})])

    with repo_transport() as transport, AgentRuntime(FunctionModel(reply)) as model:
        transport.event_hooks["request"].append(lambda _: pytest.fail("Social chat should not fetch repository evidence."))
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)

    assert answer.status == "answer"
    assert answer.text
    assert not (answer.citations or answer.findings)


@pytest.mark.parametrize("verbatim", [False, True])
def test_chat_can_check_documentation_against_source_or_quote_on_request(verbatim):
    readme = "The code defaults to CPU."
    readme_line = 90 if verbatim else 1
    wording = "Yes. The README's default agrees with the implementation."

    def reply(messages, info):
        output = info.output_tools[0].name
        if not info.function_tools:
            context = json.loads(next(part.content for message in messages for part in message.parts
                                      if isinstance(part, UserPromptPart)))
            sources = context["entries"][0]["sources"]
            assert {source["quote"] for source in sources} == (
                {readme} if verbatim else {readme, 'device = "cpu"'}
            )
            return ModelResponse(parts=[ToolCallPart(output, {"accepted": [0]})])
        tools_used = {part.tool_name for message in messages for part in message.parts
                      if isinstance(part, ToolReturnPart)}
        if "read_document" not in tools_used:
            return ModelResponse(parts=[ToolCallPart("read_document", {"path": "README.md", "start_line": readme_line})])
        if not verbatim and "find_source_files" not in tools_used:
            return ModelResponse(parts=[ToolCallPart("find_source_files", {"query": "device"})])
        if not verbatim and "read_source" not in tools_used:
            return ModelResponse(parts=[ToolCallPart("read_source", {"path": "src/device.py"})])
        references = [{"evidence_id": "document:README.md:90" if verbatim else "file:README.md",
                       "start_line": readme_line, "end_line": readme_line}]
        if not verbatim:
            references.append({"evidence_id": "source:src/device.py:1", "start_line": 1, "end_line": 1})
        return ModelResponse(parts=[ToolCallPart(output, {
            "status": "answer",
            "claims": [{"text": wording, "citations": references, "quote": verbatim}],
        })])

    with repo_transport(documents={"README.md": "\n" * (readme_line - 1) + readme,
                                   "src/device.py": 'device = "cpu"'}) as transport:
        with AgentRuntime(FunctionModel(reply)) as model:
            tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
            question = ("Quote the README's statement about the default."
                        if verbatim else "Does the README correctly explain the default CPU/GPU selection?")
            answer = ask(model, tools, question)

    assert answer.text == (readme if verbatim else wording)
    assert answer.citations[0].source_url == SNAPSHOT.file_url("README.md", line=readme_line)
    if not verbatim:
        assert answer.citations[1].source_url == SNAPSHOT.file_url("src/device.py", line=1)
        assert [event.tool for event in tools.activity] == ["read_document", "find_source_files", "read_source"]


def test_chat_does_not_fetch_a_different_explicit_repository():
    def unexpected_request(messages, info):
        raise AssertionError("The model should not run for an explicit repository mismatch.")

    with repo_transport() as transport, AgentRuntime(FunctionModel(unexpected_request)) as model:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "How does https://github.com/example/other report vulnerabilities?")
    assert answer.status == "out_of_scope"
    assert "example/other" in answer.text
    assert not tools.activity


@pytest.mark.parametrize(("question", "requested", "status"), [
    ("So there isn't a model card or documentation of the model's limits?",
     ["Model Documentation", "AI Transparency"], "FAIL"),
    ("Am I right that there's nowhere in the repo to report security issues?",
     ["Security"], "FAIL"),
    ("Does this project include a README and an approved license?", ["Documentation", "Licensing"], "PASS"),
])
def test_chat_checks_requested_controls_when_no_assessment_exists(question, requested, status):
    selections = []
    wording = ("The reviewed repository supports both checks." if status == "PASS" else
               "The review didn't find the evidence required for the requested checks.")

    def reply(messages, info):
        output = info.output_tools[0]
        fields = output.parameters_json_schema["properties"]
        if "status" in fields:
            context = json.loads(next(part.content for message in messages for part in message.parts
                                      if isinstance(part, UserPromptPart)))
            if context["history"]:
                assert [finding["control"] for finding in context["findings"]] == requested
            result = {"status": "check_controls", "requested_controls": requested}
        elif "documentation" in fields:
            selections.append(output.name)
            result = {}
        elif "text" in fields:
            result = {"text": wording}
        elif "accepted" in fields:
            result = {"accepted": [0]}
        else:
            result = {key: {"status": "FAIL"} for key in ("model_documentation", "ai_transparency")}
        return ModelResponse(parts=[ToolCallPart(output.name, result)])

    with repo_transport(objective=True, documents={"README.md": "A command-line tool for managing build jobs."}) as transport:
        with AgentRuntime(FunctionModel(reply)) as model:
            tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
            answer = ask(model, tools, question)
            if "Model Documentation" in requested:
                history = (ChatTurn(question, answer.text, findings=answer.findings),)
                follow_up = ask(model, tools, "Could you check the repository and answer?", history=history)
                assert follow_up.findings == answer.findings
                assert len(selections) == 1

    assert answer.status == "answer"
    assert [finding.control for finding in answer.findings] == requested
    assert all(finding.status == status for finding in answer.findings)
    assert answer.text == wording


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


@pytest.mark.parametrize(("repair_accepted", "excerpt_only"), [(True, [0]), (False, [0]), (True, [])])
def test_chat_rewrites_only_supported_evidence_when_a_claim_overstates_it(repair_accepted, excerpt_only):
    wording = "The evaluation report is where limitations are discussed."

    def reply(messages, info):
        output = info.output_tools[0]
        fields = output.parameters_json_schema["properties"]
        if "text" in fields:
            return ModelResponse(parts=[ToolCallPart(output.name, {"text": wording})])
        if not info.function_tools:
            context = json.loads(next(part.content for message in messages for part in message.parts
                                      if isinstance(part, UserPromptPart)))
            review = ({"accepted": [0] if repair_accepted else []} if context["entries"][0]["claim"] == wording else
                      {"accepted": [], "excerpt_only": excerpt_only, "unanswered": ["the exact error rate"]})
            return ModelResponse(parts=[ToolCallPart(output.name, review)])
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart("read_document", {"path": "reports/eval.md"})])
        return ModelResponse(parts=[ToolCallPart(output.name, {
            "status": "answer", "claims": [{
                "text": "No error rate exists anywhere in the repository, but the report lists limitations.",
                "citations": [{"evidence_id": "file:reports/eval.md"}],
            }],
        })])

    with repo_transport() as transport, AgentRuntime(FunctionModel(reply)) as model:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "What was the error rate? What limitations are described?")
    assert answer.coverage == ("partial" if repair_accepted else "unverified")
    assert (wording in answer.text) == repair_accepted
    assert "Limitations are documented here." not in answer.text
    assert answer.citations[0].quote == "Limitations are documented here."
    assert "the exact error rate" in answer.text
    assert "anywhere" not in answer.text
