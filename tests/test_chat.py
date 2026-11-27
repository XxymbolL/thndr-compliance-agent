import json
from pathlib import Path

import pytest

from test_agent import ScriptedModel, call
from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance.agent import AssessmentResult, EvidenceTools
from thndr_compliance.assessment import assess_security
from thndr_compliance.chat import ask
from thndr_compliance.github import GitHubClient, SECURITY_PATHS
from thndr_compliance.llm import GatewayError, ModelReply, ToolCall, ToolResult


def test_question_first_chat_uses_tools_and_verifies_sources():
    model = ScriptedModel([
        call("read_document", {"path": "reports/eval.md"}),
        ModelReply(json.dumps({
            "status": "answer", "answer": "The evaluation document discusses limitations.",
            "citations": [{"evidence_id": "file:reports/eval.md", "quote": "Limitations are documented here."}],
        })),
    ])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Where are limitations documented?")

    assert answer.status == "answer"
    assert answer.citations[0].source_url.endswith("/reports/eval.md#L1")
    assert tools.activity[0].tool == "read_document"


def test_chat_observes_completed_tools_in_order_before_the_next_model_request():
    from thndr_compliance.agent import ActivityEvent

    expected = [
        ActivityEvent("list_candidate_documents", "repository", "ok"),
        ActivityEvent("read_document", "models/model_card.md", "unavailable"),
        ActivityEvent("read_document", "repository", "unavailable"),
    ]
    observed = []

    class ObservedModel(ScriptedModel):
        def complete(self, messages, **kwargs):
            if any(isinstance(message, ToolResult) for message in messages):
                assert observed == expected
            return super().complete(messages, **kwargs)

    model = ObservedModel([
        ModelReply("", (
            ToolCall("list", "list_candidate_documents", "{}"),
            ToolCall("blocked", "read_document", '{"path":"models/model_card.md"}'),
            ToolCall("outside", "read_document", '{"path":"private-argument.md"}'),
        )),
        GatewayError("Gateway unavailable after retrieval."),
    ])
    with repo_transport(file_status=429) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "What is in the model card?", on_activity=observed.append)

    assert answer.status == "unverified"
    assert answer.text == "Gateway unavailable after retrieval."
    assert tools.activity == observed == expected


def test_follow_up_can_reuse_a_verified_assessment_finding():
    from thndr_compliance.assessment import Citation, Finding
    from thndr_compliance.chat import ChatTurn

    source = SNAPSHOT.file_url("reports/eval.md", line=1)
    report = AssessmentResult(SNAPSHOT, (("AI Transparency", "Use and limitation", Finding(
        "PASS", "The limitation is described.", citations=(Citation(source, "Accuracy can fall."),)
    )),), ())
    model = ScriptedModel([ModelReply(json.dumps({
        "status": "answer", "answer": "Accuracy can fall.",
        "citations": [{"evidence_id": "finding:0:0"}],
    }))])

    observed = []
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        earlier = ChatTurn("What about transparency?", "It passed.")
        answer = ask(model, tools, "Which limitation?", report=report, history=(earlier,), on_activity=observed.append)

    assert answer.citations == (Citation(source, "Accuracy can fall."),)
    assert any(message.content == "What about transparency?" for message in model.requests[0][0])
    assert observed == tools.activity == []


def test_chat_withholds_unverified_answers_and_limits_external_compliance_verdicts():
    model = ScriptedModel([
        ModelReply('{"status":"answer","answer":"Invented result.","citations":[]}'),
        ModelReply('{"status":"unverified"}'),
        ModelReply('{"status":"out_of_scope","answer":"Unsupported compliance claim."}'),
    ])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        assert ask(model, tools, "What was never documented?").status == "unverified"
        answer = ask(model, tools, "Does this meet all GDPR requirements?")

    assert answer.status == "out_of_scope"
    assert "five repository controls" in answer.text


def test_streamlit_keeps_tool_activity_with_its_turn_and_repository(monkeypatch):
    from contextlib import contextmanager
    import httpx
    from streamlit.testing.v1 import AppTest

    from thndr_compliance.agent import ActivityEvent

    def respond(request):
        segments = request.url.path.split("/")
        slug = "/".join(segments[2:4])
        sha = ("a" if slug.endswith("/research") else "b") * 40
        if len(segments) == 4:
            return httpx.Response(200, json={"full_name": slug, "default_branch": "main", "private": False})
        assert segments[4:] == ["commits", "main"]
        return httpx.Response(200, json={"sha": sha})

    @contextmanager
    def fake_github():
        with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
            yield GitHubClient(transport)

    rejected_read = call("read_document", {"path": ["private-argument.md"]})
    out_of_scope = ModelReply('{"status":"out_of_scope"}')
    model = ScriptedModel([
        rejected_read, GatewayError("Gateway unavailable after retrieval."),
        out_of_scope,
        rejected_read, out_of_scope,
    ])

    @contextmanager
    def fake_model():
        yield model

    monkeypatch.setattr("thndr_compliance.github.open_github_client", fake_github)
    monkeypatch.setattr("thndr_compliance.llm.model_client_from_env", fake_model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.radio(key="workspace_page").set_value("Chat").run()
    app.text_input[0].set_value("https://github.com/example/research").run()
    app.chat_input[0].set_value("Read the first repository.").run()
    first = app.session_state["chat_history"][0]
    assert first.answer == "Gateway unavailable after retrieval."
    assert first.activity == (ActivityEvent("read_document", "repository", "rejected"),)
    assert [panel.label for panel in app.get("expander")] == ["Tool activity · 1"]
    activity_row, = [html.proto.body for html in app.get("html") if 'class="th-tool-event"' in html.proto.body]
    assert "Rejected" in activity_row and "repository" in activity_row
    assert "private-argument.md" not in activity_row

    app.chat_input[0].set_value("Certify the first repository.").run()
    earlier, later = app.session_state["chat_history"]
    assert earlier == first
    assert later.activity == ()
    assert [panel.label for panel in app.get("expander")] == ["Tool activity · 1"]

    app.text_input[0].set_value("https://github.com/example/other").run()
    assert not app.get("chat_message")
    assert not app.get("expander")
    app.chat_input[0].set_value("Certify the second repository.").run()

    assert not app.exception
    history = app.session_state["chat_history"]
    assert [entry.question for entry in history] == ["Certify the second repository."]
    assert app.session_state["review_tools"].snapshot.commit_sha == "b" * 40
    assert all(message.content != "Certify the first repository." for message in model.requests[-1][0])
    assert [panel.label for panel in app.get("expander")] == ["Tool activity · 1"]
    next(button for button in app.button if button.label == "New chat").click().run()
    assert not app.session_state["chat_history"]
    assert not app.get("expander")
    assert app.session_state["review_tools"].activity == list(history[0].activity)
    assert app.session_state["review_tools"].snapshot.commit_sha == "b" * 40


@pytest.mark.parametrize("first_reply", [
    "Malformed output.",
    '{"status":"answer","answer":"Unsupported","citations":[{"evidence_id":"file:reports/eval.md","quote":"Invented"}]}',
])
def test_chat_repairs_invalid_reply_using_pinned_tool_results(first_reply):
    quote = "Limitations are documented here."
    reply = {"status": "answer", "answer": quote,
             "citations": [{"evidence_id": "file:reports/eval.md", "quote": quote}]}
    model = ScriptedModel([
        call("read_document", {"path": "reports/eval.md"}), ModelReply(first_reply), ModelReply(json.dumps(reply)),
    ])
    observed = []
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Where are limitations documented?", on_activity=observed.append)

    assert answer.status == "answer"
    assert answer.citations[0].source_url == SNAPSHOT.file_url("reports/eval.md", line=1)
    assert not answer.findings
    assert len(model.requests) == 3
    assert len(observed) == 1 and observed == tools.activity
    replay = model.requests[-1][0]
    assert any(isinstance(message, ToolResult) and quote in message.content for message in replay)
    assert not any(isinstance(message, ModelReply) and not message.tool_calls for message in replay)


def test_chat_repair_does_not_exceed_the_turn_budget():
    model = ScriptedModel([call("list_candidate_documents")] * 4 + [ModelReply("Unreadable response.")])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Where are the limitations?")

    assert answer.status == "unverified"
    assert "model-round limit" in answer.text
    assert len(model.requests) == 5
    assert len(tools.activity) == 4


@pytest.mark.parametrize("target", [
    "https://github.com/example/other",
    "repository example/other",
    "https://github.com/example/research/commit/" + "b" * 40,
    "commit " + "b" * 7,
    "branch `release`",
])
def test_explicit_other_repository_or_revision_is_out_of_scope(target):
    model = ScriptedModel([])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, f"What does the security policy say for {target}?")

    assert answer.status == "out_of_scope"
    assert SNAPSHOT.commit_sha in answer.text
    assert not tools.activity


def test_security_follow_up_uses_model_and_displays_the_saved_finding():
    report = AssessmentResult(SNAPSHOT, (("Security", "Policy", assess_security(SNAPSHOT, None)),), ())
    model = ScriptedModel([
        ModelReply(json.dumps({
            "status": "answer",
            "answer": "The control passed.",
            "citations": [{"evidence_id": "finding:0"}],
        })),
    ])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Why did Security fail?", report=report)

    assert len(model.requests) == 1
    assert not answer.citations
    assert len(answer.findings) == 1
    finding = answer.findings[0]
    assert (finding.control, finding.status, finding.missing_paths) == ("Security", "FAIL", SECURITY_PATHS)
    assert "Security · FAIL" in answer.text
    assert "passed" not in answer.text


def test_unknown_finding_id_is_not_reused_across_turns():
    report = AssessmentResult(SNAPSHOT, (("Security", "Policy", assess_security(SNAPSHOT, None)),), ())
    reply = ModelReply('{"status":"answer","answer":"No policy.","citations":[{"evidence_id":"finding:0"}]}')
    model = ScriptedModel([reply, reply, reply])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        assert ask(model, tools, "What did the policy check find?", report=report).findings
        answer = ask(model, tools, "What did the policy check find?")

    assert answer.status == "unverified"
    assert not answer.findings
