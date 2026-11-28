import json
from pathlib import Path

import pytest

from test_agent import ScriptedModel, approvals, call
from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance.agent import AssessmentResult, EvidenceTools
from thndr_compliance.assessment import assess_security
from thndr_compliance.chat import ask
from thndr_compliance.github import GitHubClient, SECURITY_PATHS
from thndr_compliance.llm import GatewayError, ModelReply, ToolCall, ToolResult


def answer_reply(text, *references):
    return ModelReply(json.dumps({"status": "answer", "parts": [{"text": text, "citations": list(references)}]}))


def test_question_first_chat_uses_tools_and_verifies_sources():
    model = ScriptedModel([
        call("read_document", {"path": "reports/eval.md"}),
        answer_reply("The evaluation document discusses limitations.",
                     {"evidence_id": "file:reports/eval.md", "quote": "Limitations are documented here."}),
        approvals(True),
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
    model = ScriptedModel([answer_reply("Accuracy can fall.", {"evidence_id": "finding:0:0"}), approvals(True)])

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
    answer_reply("Unsupported", {"evidence_id": "file:reports/eval.md", "quote": "Invented"}).content,
])
def test_chat_repairs_invalid_reply_using_pinned_tool_results(first_reply):
    quote = "Limitations are documented here."
    model = ScriptedModel([
        call("read_document", {"path": "reports/eval.md"}),
        ModelReply(first_reply),
        answer_reply(quote, {"evidence_id": "file:reports/eval.md", "quote": quote}),
        approvals(True),
    ])
    observed = []
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Where are limitations documented?", on_activity=observed.append)

    assert answer.status == "answer"
    assert answer.citations[0].source_url == SNAPSHOT.file_url("reports/eval.md", line=1)
    assert not answer.findings
    assert len(model.requests) == 4
    assert len(observed) == 1 and observed == tools.activity
    replay = model.requests[2][0]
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
    "example/other",
    "tag v0.4.0",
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


@pytest.mark.parametrize("verdict", [approvals(False), GatewayError("Verifier unavailable.")])
def test_security_follow_up_keeps_the_saved_finding_when_prose_cannot_be_verified(verdict):
    report = AssessmentResult(SNAPSHOT, (("Security", "Policy", assess_security(SNAPSHOT, None)),), ())
    model = ScriptedModel([answer_reply("The control passed.", {"evidence_id": "finding:0"}), verdict])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Why did Security fail?", report=report)

    assert len(model.requests) == 2
    assert not answer.citations
    assert len(answer.findings) == 1
    finding = answer.findings[0]
    assert (finding.control, finding.status, finding.missing_paths) == ("Security", "FAIL", SECURITY_PATHS)
    assert "The control passed." not in answer.text


def test_unknown_finding_id_is_not_reused_across_turns():
    report = AssessmentResult(SNAPSHOT, (("Security", "Policy", assess_security(SNAPSHOT, None)),), ())
    reply = ModelReply('{"status":"answer","findings":["finding:0"]}')
    model = ScriptedModel([reply, reply, reply])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        assert ask(model, tools, "What did the policy check find?", report=report).findings
        answer = ask(model, tools, "What did the policy check find?")

    assert answer.status == "unverified"
    assert not answer.findings


def test_chat_recovers_a_qualitative_answer_and_withholds_an_unsupported_measurement():
    quote = "The model may add words that were never spoken."
    question = "What is the Spanish hallucination rate? If unavailable, quote the general limitation."
    reference = {"evidence_id": "file:model-card.md", "quote": quote}
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        ModelReply('{"status":"unverified"}'),
        ModelReply(json.dumps({
            "status": "answer",
            "parts": [
                {"text": "It guarantees 99% accuracy for Spanish.", "citations": [reference]},
                {"text": "The card documents a general risk of extra words.", "citations": [reference]},
            ],
            "unanswered": ["Spanish hallucination rate"],
        })),
        approvals(True),  # Only the qualitative part should reach the verifier.
    ])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)

    assert answer.status == "answer"
    assert "general risk" in answer.text and "Spanish hallucination rate" in answer.text
    assert "99%" not in answer.text
    assert answer.citations[0].quote == quote
    messages, tools = model.requests[-1]
    assert not tools
    checks = json.loads(messages[-1].content)
    assert checks and all("99%" not in check["claim"] for check in checks)


def test_numeric_claim_is_rendered_as_the_verified_qualified_passage():
    quote = "Accuracy was 99% on a small English-only evaluation."
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        ModelReply(json.dumps({
            "status": "answer",
            "parts": [{"text": "It scored 99% on this evaluation.", "citations": [
                {"evidence_id": "file:model-card.md", "quote": quote},
            ]}],
        })),
        approvals(True),
    ])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), "What accuracy was measured?")

    assert answer.text == quote
    assert answer.citations[0].quote == quote


def test_mixed_follow_up_displays_supported_prose_and_canonical_finding():
    from streamlit.testing.v1 import AppTest
    from thndr_compliance.chat import ChatTurn

    report = AssessmentResult(SNAPSHOT, (("Security", "Policy", assess_security(SNAPSHOT, None)),), ())
    reference = {"evidence_id": "finding:0", "quote": report.controls[0][2].remediation}
    supported = "This finding does not establish whether known vulnerabilities exist."
    invented = "It establishes that at least one vulnerability is unpatched."
    model = ScriptedModel([
        ModelReply(json.dumps({
            "status": "answer",
            "parts": [
                {"text": supported, "citations": [reference]},
                {"text": invented, "citations": [reference]},
            ],
            "findings": ["finding:0"],
        })),
        approvals(True, False),
    ])
    question = "What does Security FAIL mean? Does it establish known unpatched vulnerabilities?"
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question, report=report)
    assert answer.findings[0].status == "FAIL"
    assert supported in answer.text and invented not in answer.text

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.session_state["review_tools"] = tools
    app.session_state["chat_history"] = (ChatTurn(question, answer.text, answer.citations, (), answer.findings),)
    app.text_input[0].set_value("https://github.com/example/research")
    app.radio(key="workspace_page").set_value("Chat").run()
    rendered = [element.value for element in app.text]
    assert not app.exception
    assert supported in "\n".join(rendered)
    assert "Security · FAIL" in rendered


def test_later_chat_turns_retry_failed_reads_and_reuse_successes():
    from thndr_compliance.github import DocumentEvidence, FileInventory, GitHubError

    path = "model-card.md"
    quote = "The model can omit words."
    requests = []

    class GitHub:
        def list_files(self, snapshot):
            assert snapshot == SNAPSHOT
            return FileInventory(frozenset({path}), True)

        def get_readme(self, snapshot):
            return None

        def get_file(self, snapshot, requested_path):
            requests.append((snapshot, requested_path))
            if len(requests) == 1:
                raise GitHubError("GitHub returned HTTP 503.")
            return DocumentEvidence(requested_path, quote)

    tools = EvidenceTools(GitHub(), SNAPSHOT)
    read = call("read_document", {"path": path})
    ask(ScriptedModel([read, read, ModelReply('{"status":"unverified"}')]), tools, "Which limitation?")
    reply = ModelReply(json.dumps({"status": "answer", "parts": [
        {"text": quote, "citations": [{"evidence_id": f"file:{path}", "quote": quote}]},
    ]}))
    for _ in range(2):
        answer = ask(ScriptedModel([read, reply, approvals(True)]), tools, "Which limitation?")
        assert answer.citations[0].source_url == SNAPSHOT.file_url(path, line=1)
    assert requests == [(SNAPSHOT, path), (SNAPSHOT, path)]


def test_chat_cross_check_sees_qualifier_outside_a_numeric_excerpt():
    line = "We cannot guarantee 99% accuracy in production."
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        answer_reply("The model guarantees 99% accuracy.",
                     {"evidence_id": "file:model-card.md", "quote": "guarantee 99% accuracy"}),
        approvals(False),
    ])
    with repo_transport(extra_documents={"model-card.md": line}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), "Is there an accuracy guarantee?")

    assert answer.status == "unverified"
    assert not answer.citations
    assert "99%" not in answer.text
    assert line in model.requests[-1][0][-1].content


def test_document_path_is_not_interpreted_as_a_repository_switch():
    model = ScriptedModel([ModelReply('{"status":"unverified"}')])
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), "What is in docs/guide.md?")

    assert answer.status == "unverified"
    assert len(model.requests) == 1


def test_qualitative_quote_survives_rejection_of_a_broader_absence_claim():
    quote = "Predictions may include words that were never spoken, a behavior known as hallucination."
    question = "What is the Spanish hallucination rate? If unavailable, quote the general hallucination limitation."
    unsupported = "No exact Spanish hallucination rate is published anywhere in this repository."
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        ModelReply(json.dumps({
            "status": "answer",
            "parts": [{"text": f"{unsupported} {quote}",
                       "citations": [{"evidence_id": "file:model-card.md", "quote": quote}]}],
            "unanswered": ["Spanish hallucination rate"],
        })),
        approvals(True, True),
    ])
    with repo_transport(extra_documents={"model-card.md": f"# Model card\n{quote}"}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)

    assert unsupported not in answer.text
    checks = json.loads(model.requests[-1][0][-1].content)
    assert len(checks) == 1 and checks[0]["fallback"]
    assert quote in answer.text and "I could not verify Spanish hallucination rate" in answer.text
    assert answer.citations[0].source_url == SNAPSHOT.file_url("model-card.md", line=2)
    assert len(model.requests) == 3


def test_requested_fallback_displays_the_whole_qualifying_statement():
    fragment = "This may result from the training data."
    passage = f"The model may hallucinate on noisy recordings. {fragment}"
    question = "What is the Spanish hallucination rate? If unavailable, quote the general hallucination limitation."
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        ModelReply(json.dumps({
            "status": "answer",
            "parts": [{
                "text": "The model may hallucinate on noisy recordings.",
                "citations": [{"evidence_id": "file:model-card.md", "quote": fragment}],
            }],
            "unanswered": ["Spanish hallucination rate"],
        })),
        approvals(True, True),
    ])
    with repo_transport(extra_documents={"model-card.md": passage}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)

    assert passage in answer.text
    assert [source.quote for source in answer.citations] == [passage]


@pytest.mark.parametrize("draft_fails", [False, True])
def test_quote_fallback_can_use_shared_evidence_when_drafting_stops(draft_fails):
    quote = "The model may hallucinate and include words that were never spoken."
    question = "What is the Spanish hallucination rate? If unavailable, quote the general hallucination limitation."
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        *([GatewayError("The draft request timed out.")] if draft_fails else [call("list_candidate_documents")] * 4),
        approvals(True),
    ])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question)

    assert answer.status == "answer"
    assert quote in answer.text and "could not be verified" in answer.text
    assert len(tools.activity) == (1 if draft_fails else 4)
    assert len(model.requests) == (3 if draft_fails else 6)
    assert not model.requests[-1][1]


def test_saved_documentation_status_does_not_answer_an_unverified_guarantee():
    from thndr_compliance.assessment import Finding

    report = AssessmentResult(SNAPSHOT, (
        ("Model Documentation", "Describes the model", Finding("PASS", "The model card describes the model.")),
    ), ())
    model = ScriptedModel([ModelReply('{"status":"answer","findings":["finding:0"]}')])
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "Does the model card guarantee 99% accuracy?", report=report)

    assert "I could not verify the requested guarantee at this commit." in answer.text
    assert answer.findings[0].status == "PASS"
    assert "99%" not in answer.text


@pytest.mark.parametrize("observed", [True, False])
def test_measurement_verifier_receives_enclosing_heading_and_table_notes(observed):
    path = "model-card.md"
    title = "# Measured evaluation" if observed else "# Fictional formatting example"
    caption = "Results table for Alpha."
    table = "| Model | Accuracy |\n| --- | --- |\n| Alpha | 99% |"
    note = "Note: The rows use the same display format."
    document = f"{title}\n\n## Accuracy\n\n{caption}\n\n{table}\n\n{note}"
    model = ScriptedModel([
        call("read_document", {"path": path}),
        answer_reply("Alpha scored 99% accuracy.", {"evidence_id": f"file:{path}", "quote": table}),
        approvals(observed),
    ])
    with repo_transport(extra_documents={path: document}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), "What accuracy did Alpha achieve?")

    context = json.loads(model.requests[-1][0][-1].content)[0]["sources"][0]["context"]
    assert all(piece in context for piece in (title, "## Accuracy", caption, note, table))
    assert answer.status == ("answer" if observed else "unverified")
    assert bool(answer.citations) == observed


def test_optional_repair_failure_preserves_the_saved_finding_and_unanswered_topic():
    report = AssessmentResult(SNAPSHOT, (("Security", "Policy", assess_security(SNAPSHOT, None)),), ())
    model = ScriptedModel([
        ModelReply(json.dumps({"status": "answer", "findings": ["finding:0"],
                               "unanswered": ["known vulnerabilities"]})),
        GatewayError("Temporary model failure during repair."),
    ])
    question = "What does Security FAIL establish? If it does not establish known vulnerabilities, quote the evidence."
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, report=report)

    assert answer.status == "answer"
    assert answer.findings[0].control == "Security" and answer.findings[0].status == "FAIL"
    assert "I could not verify known vulnerabilities at this commit." in answer.text
    assert "Temporary model failure during repair." in answer.text
    assert len(model.requests) == 2


@pytest.mark.parametrize("note,expected", [
    ("Measured test-set result.", "answer"),
    ("Synthetic example.\n    No evaluation was run.", "unverified"),
    (None, "unverified"),
])
def test_measurement_footnote_is_resolved_across_sections(note, expected):
    path = "model-card.md"
    table = "| Model | Accuracy |\n| --- | --- |\n| Alpha | 99%[^method] |"
    document = f"# Evaluation\n\n{table}"
    if note is not None:
        document += f"\n\n## Method notes\n\n[^method]: {note}"

    class NoteVerifier(ScriptedModel):
        def complete(self, messages, *, tools=()):
            if tools:
                return super().complete(messages, tools=tools)
            self.requests.append((tuple(messages), tools))
            context = json.loads(messages[-1].content)[0]["sources"][0]["context"]
            return approvals("No evaluation was run." not in context)

    model = NoteVerifier([
        call("read_document", {"path": path}),
        answer_reply("Alpha scored 99% accuracy.", {"evidence_id": f"file:{path}", "quote": table}),
    ])
    with repo_transport(extra_documents={path: document}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), "What accuracy did Alpha achieve?")

    assert answer.status == expected
    if note is None:
        assert len(model.requests) == 2
    else:
        context = json.loads(model.requests[-1][0][-1].content)[0]["sources"][0]["context"]
        assert f"[^method]: {note}" in context
    if expected == "answer":
        assert answer.citations[0].quote == table
        assert answer.citations[0].source_url == SNAPSHOT.file_url(path, line=3) + "-L5"
    else:
        assert not answer.citations and "99%" not in answer.text


@pytest.mark.parametrize("has_unanswered_topic", [True, False])
def test_qualitative_fallback_can_be_verified_without_successful_chat_repair(has_unanswered_topic):
    quote = "The model may hallucinate and include words that were never spoken."
    question = "What is the Spanish hallucination rate? If unavailable, quote the general hallucination limitation."
    topic = "Spanish hallucination rate"
    draft = {"status": "unverified", "unanswered": [topic] if has_unanswered_topic else []}
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        ModelReply(json.dumps(draft)),
        approvals(True) if has_unanswered_topic else GatewayError("Temporary model failure during repair."),
        approvals(True),
    ])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)

    assert answer.status == "answer"
    assert quote in answer.text
    assert [source.quote for source in answer.citations] == [quote]
    assert not model.requests[-1][1]
    if has_unanswered_topic:
        assert f"I could not verify {topic} at this commit." in answer.text
        assert len(model.requests) == 3
    else:
        assert "Temporary model failure during repair." in answer.text
