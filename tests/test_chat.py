import json
from pathlib import Path

import pytest

from test_agent import source_ref, ScriptedModel, approvals, call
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
                     source_ref("reports/eval.md")),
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
    answer_reply("Unsupported", source_ref("reports/eval.md", 2)).content,
])
def test_chat_repairs_invalid_reply_using_pinned_tool_results(first_reply):
    quote = "Limitations are documented here."
    model = ScriptedModel([
        call("read_document", {"path": "reports/eval.md"}),
        ModelReply(first_reply),
        answer_reply(quote, source_ref("reports/eval.md")),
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
    assert not model.requests[2][1]
    assert quote in replay[-1].content
    assert not any(isinstance(message, ToolResult) for message in replay)
    assert not any(isinstance(message, ModelReply) and not message.tool_calls for message in replay)


def test_chat_repair_does_not_exceed_the_turn_budget():
    model = ScriptedModel([call("list_candidate_documents")] * 3 + [ModelReply("Unreadable response.")])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Where are the limitations?")

    assert answer.status == "unverified"
    assert "no new evidence or review progress" in answer.text
    assert len(model.requests) == 4
    assert not model.requests[-1][1]
    assert len(tools.activity) == 3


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
    model = ScriptedModel([reply, approvals(True), reply, reply])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        assert ask(model, tools, "What did the policy check find?", report=report).findings
        answer = ask(model, tools, "What did the policy check find?")

    assert answer.status == "unverified"
    assert not answer.findings


def test_chat_recovers_a_qualitative_answer_and_withholds_an_unsupported_measurement():
    quote = "The model may add words that were never spoken."
    question = "What is the Spanish hallucination rate? If unavailable, quote the general limitation."
    reference = source_ref("model-card.md")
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


@pytest.mark.parametrize(("question", "claim", "quote"), [
    ("What accuracy was measured?", "It scored 99% on this evaluation.",
     "Accuracy was 99% on a small English-only evaluation."),
    ("What exact percentage of held-out objects were missed?", "The classifier missed 3% of held-out objects.",
     "On the held-out evaluation, 3% of objects were missed."),
    ("What exact percentage of held-out objects were missed? If unavailable, quote the general limitation.",
     "The classifier missed 3% of held-out objects.", "On the held-out evaluation, 3% of objects were missed."),
])
def test_numeric_claim_is_rendered_as_the_verified_qualified_passage(question, claim, quote):
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        ModelReply(json.dumps({
            "status": "answer",
            "parts": [{"text": claim, "citations": [
                source_ref("model-card.md"),
            ]}],
        })),
        approvals(True),
    ])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)

    assert answer.text == quote
    assert answer.citations[0].quote == quote
    assert answer.coverage == "complete"


def test_mixed_follow_up_displays_supported_prose_and_canonical_finding():
    from streamlit.testing.v1 import AppTest
    from thndr_compliance.chat import ChatTurn

    report = AssessmentResult(SNAPSHOT, (("Security", "Policy", assess_security(SNAPSHOT, None)),), ())
    reference = {"evidence_id": "finding:0"}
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

        def get_license(self, snapshot):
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
        {"text": quote, "citations": [source_ref(path)]},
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
                     source_ref("model-card.md")),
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
                       "citations": [source_ref("model-card.md", 2)]}],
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
                "citations": [source_ref("model-card.md")],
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
        *([GatewayError("The draft request timed out."), approvals(True)] if draft_fails else [
            call("list_candidate_documents"), call("list_candidate_documents"),
            approvals(True), ModelReply('{"status":"unverified"}'),
        ]),
    ])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question)

    assert answer.status == "answer"
    assert quote in answer.text and "I could not verify Spanish hallucination rate" in answer.text
    assert len(tools.activity) == (1 if draft_fails else 3)
    assert len(model.requests) == (3 if draft_fails else 5)
    assert not model.requests[-1][1]


def test_saved_documentation_status_does_not_answer_an_unverified_guarantee():
    from thndr_compliance.assessment import Finding

    report = AssessmentResult(SNAPSHOT, (
        ("Model Documentation", "Describes the model", Finding("PASS", "The model card describes the model.")),
    ), ())
    model = ScriptedModel([ModelReply('{"status":"answer","findings":["finding:0"]}'), approvals(False)])
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "Does the model card guarantee 99% accuracy?", report=report)

    assert "I could not verify the requested guarantee at this commit." in answer.text
    assert not answer.findings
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
        answer_reply("Alpha scored 99% accuracy.", source_ref(path, 7, 9)),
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
        answer_reply("Alpha scored 99% accuracy.", source_ref(path, 3, 5)),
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
        approvals(True),
        *([] if has_unanswered_topic else [GatewayError("Temporary model failure during repair.")]),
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


def test_detected_license_terms_are_readable_without_changing_formal_license_status():
    from thndr_compliance.agent import run_assessment

    wording = "Model weights may be used for research only."
    with repo_transport(objective=True, extra_documents={"LICENSE": wording},
                        license_spdx="NOASSERTION") as transport:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        report = run_assessment(github, SNAPSHOT, None, tools=tools)
        model = ScriptedModel([
            call("list_candidate_documents"),
            call("search_repository_evidence", {"query": "model weights research"}),
            call("read_document", {"path": "LICENSE"}),
            answer_reply(wording, source_ref("LICENSE")),
            approvals(True),
        ])
        question = "What terms apply to the model weights?"
        answer = ask(model, tools, question, report=report)
        listed = json.loads(model.requests[1][0][-1].content)
        searched = json.loads(model.requests[2][0][-1].content)
        license_hit = next(source for source in searched["matches"] if source["path"] == "LICENSE")
        reference = {"evidence_id": license_hit["evidence_id"], "start_line": 1, "end_line": 1}
        warm_model = ScriptedModel([answer_reply(wording, reference), approvals(True)])
        warm_answer = ask(warm_model, tools, question, report=report)
        quote_model = ScriptedModel([answer_reply(wording, reference), approvals(True)])
        quoted = ask(quote_model, tools, f"{question} Quote the license terms.", report=report)
        assert quoted.citations == answer.citations and not quote_model.requests[-1][1]
        assert not any(isinstance(message, ToolResult) for message in warm_model.requests[0][0])

    assert "LICENSE" in listed["candidates"]
    assert warm_answer == answer
    assert report.controls[1][2].status == "UNKNOWN"
    assert "LICENSE" not in report.coverage.reviewed
    assert answer.citations[0].quote == wording
    assert answer.citations[0].source_url == SNAPSHOT.file_url("LICENSE", line=1)


def test_unrelated_panel_is_checked_in_the_same_batch_as_the_answer():
    from thndr_compliance.assessment import Finding

    quote = "65% of the training data is English audio."
    report = AssessmentResult(SNAPSHOT, (("Security", "Reporting policy", Finding("FAIL", "No policy.")),), ())
    draft = json.loads(answer_reply("65% of the training data is English audio.", source_ref("README.md")).content)
    draft["findings"] = ["finding:0"]
    model = ScriptedModel([
        call("read_document", {"path": "README.md"}), ModelReply(json.dumps(draft)), approvals(True, False),
    ])
    with repo_transport(extra_documents={"README.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "What does the 65% describe?", report=report)

    assert answer.text == quote
    assert not answer.findings
    checks = json.loads(model.requests[-1][0][-1].content)
    assert checks[1]["finding_relevance"]["control"] == "Security"


def test_expired_repair_keeps_verified_excerpt_finding_and_exact_unanswered_topic(monkeypatch):
    from thndr_compliance.timing import TurnBudget

    elapsed = 0
    quote = "The model sometimes inserts extra words."
    question = "What did Security fail on, and what is the Spanish hallucination rate? Quote a general limitation."
    report = AssessmentResult(SNAPSHOT, (("Security", "Policy", assess_security(SNAPSHOT, None)),), ())

    class SlowRepair(ScriptedModel):
        def complete(self, messages, *, tools=()):
            if not tools and "Use references already shared" in messages[-1].content:
                nonlocal elapsed
                elapsed = 91
            return super().complete(messages, tools=tools)

    monkeypatch.setattr("thndr_compliance.timing.monotonic", lambda: elapsed)
    draft = {
        "status": "answer", "findings": ["finding:0"], "unanswered": ["spanish hallucination rate"],
        "parts": [
            {"text": quote, "citations": [source_ref("model-card.md")]},
            {"text": "Unsupported.", "citations": [source_ref("missing.md")]},
        ],
    }
    model = SlowRepair([
        call("read_document", {"path": "model-card.md"}), ModelReply(json.dumps(draft)), approvals(True),
        ModelReply('{"status":"unverified"}'),
    ])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, report=report,
                     turn=TurnBudget("chat", 90, started=0))

    assert answer.status == "answer"
    assert answer.findings[0].control == "Security"
    assert answer.citations[0].quote == quote
    assert "I could not verify Spanish hallucination rate at this commit." in answer.text
    assert "time budget expired" in answer.text



@pytest.mark.parametrize(("question", "quote", "topic", "draft_mode"), [
    (
        "What is the small-object error rate? If unavailable, quote the general limitation.",
        "The classifier sometimes misses very small objects.",
        "small-object error rate",
        "valid",
    ),
    (
        "What exact percentage of Spanish-language transcriptions contain hallucinations? "
        "If unavailable, quote the general hallucination limitation.",
        "The model may hallucinate and include words that were never spoken.",
        "exact percentage of Spanish-language transcriptions contain hallucinations",
        "fallback",
    ),
    (
        "What exact percentage of Spanish-language transcriptions contain hallucinations?",
        "The model may hallucinate and include words that were never spoken.",
        "exact percentage of Spanish-language transcriptions contain hallucinations",
        "synthesis",
    ),
])
def test_verified_fallback_names_measurement_when_the_draft_omits_unanswered(question, quote, topic, draft_mode):
    quoted_reply = answer_reply(quote, source_ref("model-card.md"))
    replies = {
        "valid": [quoted_reply, approvals(True)],
        "fallback": [ModelReply("Unreadable draft."), approvals(True), ModelReply('{"status":"unverified"}')],
        "synthesis": [ModelReply("Unreadable draft."), quoted_reply, approvals(True)],
    }
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        *replies[draft_mode],
    ])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)

    assert answer.citations[0].quote == quote
    assert "I could not verify" in answer.text and topic in answer.text
    assert answer.coverage == "partial"


@pytest.mark.parametrize("remaining_response", ["finding", "unanswered", "timeout"])
def test_cached_license_quotes_preserve_the_spdx_part(remaining_response, monkeypatch, caplog):
    from thndr_compliance.agent import run_assessment
    from thndr_compliance.timing import TurnBudget

    elapsed = 0.0
    monkeypatch.setattr("thndr_compliance.timing.monotonic", lambda: elapsed)
    caplog.set_level("INFO", logger="thndr_compliance")
    turn = TurnBudget("chat", 90, started=0)

    class ExpiredDraft(ScriptedModel):
        def complete(self, messages, *, tools=()):
            nonlocal elapsed
            reply = super().complete(messages, tools=tools)
            if len(self.requests) <= 2:
                elapsed = 54 if tools else 72
            return reply

    wording = "You may redistribute the model weights under these conditions."
    question = "Quote the license terms for redistribution. Does the repository meet the approved SPDX list?"
    topic = "Does the repository meet the approved SPDX list"
    with repo_transport(objective=True, extra_documents={"LICENSE": wording},
                        license_spdx="NOASSERTION") as transport:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        report = run_assessment(github, SNAPSHOT, None, tools=tools)
        tools.begin_turn(chat=True)
        tools.catalog.read("LICENSE")
        if remaining_response == "finding":
            # An explicit approval question still gets the saved status if the draft omits it.
            reply = ModelReply('{"status":"unverified"}')
        elif remaining_response == "unanswered":
            reply = ModelReply(json.dumps({"status": "unverified", "unanswered": [topic]}))
        else:
            reply = ModelReply('{"status":"unverified"}')
        model_type = ExpiredDraft if remaining_response == "timeout" else ScriptedModel
        replies = [reply, approvals(True)] if remaining_response == "finding" else [reply, reply, approvals(True)]
        model = model_type(replies)
        answer = ask(model, tools, question, report=report if remaining_response == "finding" else None, turn=turn)

    assert answer.citations[0].quote == wording
    assert model.requests[0][1] and not model.requests[-1][1]
    assert wording in model.requests[0][0][-2].content
    if remaining_response == "finding":
        assert [(finding.control, finding.status) for finding in answer.findings] == [("Licensing", "UNKNOWN")]
    elif remaining_response == "unanswered":
        assert topic in answer.text
    else:
        assert topic in answer.text
        assert "time budget expired" in answer.text
        assert turn.expired_phases == {"drafting", "synthesis"}
        assert any("expired_phases=['drafting', 'synthesis']" in message
                   and "'answer': 'partial'" in message for message in caplog.messages)


@pytest.mark.parametrize("slow_phase", ["verification", "drafting"])
def test_compound_license_draft_reserves_time_for_verification(monkeypatch, slow_phase):
    from thndr_compliance.agent import run_assessment
    from thndr_compliance.timing import TurnBudget

    elapsed = 0.0
    turn = TurnBudget("chat", 90, started=0)
    clause = "You may redistribute the model weights under these conditions."
    status_explanation = "GitHub did not identify an SPDX license for the detected file."
    question = "Quote the license terms for redistribution. Does the repository meet the approved SPDX list?"

    class SlowVerifier(ScriptedModel):
        def complete(self, messages, *, tools=()):
            nonlocal elapsed
            self.requests.append((tuple(messages), tuple(tools)))
            if tools:
                elapsed += 54 if slow_phase == "drafting" else 5
                context = json.loads(next(message.content.split(": ", 1)[1] for message in messages
                                          if message.content.startswith("Active repository context: ")))
                evidence = next(item for item in context["sources"] if item["path"] == "LICENSE")
                return ModelReply(json.dumps({
                    "status": "answer",
                    "parts": [
                        {"text": clause, "citations": [{"evidence_id": evidence["evidence_id"],
                                                       "start_line": 1, "end_line": 1}]},
                        {"text": status_explanation, "citations": [{"evidence_id": "finding:1"}]},
                    ],
                }))
            elapsed += 22 if slow_phase == "drafting" else 73
            return approvals(True, True)

    monkeypatch.setattr("thndr_compliance.timing.monotonic", lambda: elapsed)
    with repo_transport(objective=True, extra_documents={"LICENSE": clause}, license_spdx="NOASSERTION") as transport:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        report = run_assessment(github, SNAPSHOT, None, tools=tools)
        tools.begin_turn(chat=True)
        tools.catalog.read("LICENSE")
        model = SlowVerifier([])
        answer = ask(model, tools, question, report=report, turn=turn)

    assert [bool(available_tools) for _, available_tools in model.requests] == [True, False]
    checks = json.loads(model.requests[-1][0][-1].content)
    assert clause in answer.text
    assert answer.coverage == "complete"
    assert [(finding.control, finding.status) for finding in answer.findings] == [("Licensing", "UNKNOWN")]
    if slow_phase == "verification":
        assert {check["claim"] for check in checks} == {clause, status_explanation}
        assert status_explanation in answer.text
        assert answer.reason is None
    else:
        assert [check["claim"] for check in checks] == [clause]
        assert "drafting time budget expired" in answer.text
        assert answer.reason == "budget"
        assert turn.expired_phases == {"drafting"}


def test_cold_fallback_is_verified_before_synthesis_expires(monkeypatch, caplog):
    from thndr_compliance.timing import TurnBudget

    elapsed = 0.0
    quote = "The classifier sometimes misclassifies very small objects."
    topic = "small-object misclassification rate"
    question = f"What is the {topic}? If unavailable, quote the general misclassification limitation."

    class SlowSynthesis(ScriptedModel):
        def complete(self, messages, *, tools=()):
            nonlocal elapsed
            self.requests.append((tuple(messages), tuple(tools)))
            if tools:
                if len(self.requests) == 1:
                    return call("read_document", {"path": "model-card.md"})
                elapsed = 54
                return ModelReply('{"status":"unverified"}')
            if "Use references already shared" in messages[-1].content:
                elapsed = 72
                return ModelReply('{"status":"unverified"}')
            if elapsed >= 72:
                elapsed = 90
            else:
                elapsed += 5
            return approvals(True)

    monkeypatch.setattr("thndr_compliance.timing.monotonic", lambda: elapsed)
    caplog.set_level("INFO", logger="thndr_compliance")
    turn = TurnBudget("chat", 90, started=0)
    model = SlowSynthesis([])
    with repo_transport(extra_documents={"model-card.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, turn=turn)

    assert any("'answer': 'partial'" in message for message in caplog.messages)
    assert turn.expired_phases == {"drafting", "synthesis"}
    assert [citation.quote for citation in answer.citations] == [quote]
    assert f"I could not verify {topic} at this commit." in answer.text
    assert json.loads(model.requests[2][0][-1].content)[0]["fallback"]


def test_saved_spdx_unknown_clears_only_the_duplicate_status_gap(caplog):
    from thndr_compliance.agent import run_assessment

    quote = "You may redistribute the model weights under these conditions."
    status_topic = "Does the repository meet the approved SPDX list"
    question = f"Quote the license terms for redistribution. {status_topic}?"
    caplog.set_level("INFO", logger="thndr_compliance")
    with repo_transport(objective=True, extra_documents={"LICENSE": quote}, license_spdx="NOASSERTION") as transport:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        report = run_assessment(github, SNAPSHOT, None, tools=tools)
        tools.begin_turn(chat=True)
        tools.catalog.read("LICENSE")
        model = ScriptedModel([ModelReply(json.dumps({"status": "unverified", "unanswered": [status_topic]})),
                               approvals(True)])
        answer = ask(model, tools, question, report=report)

    assert [(finding.control, finding.status) for finding in answer.findings] == [("Licensing", "UNKNOWN")]
    assert answer.citations[0].quote == quote
    assert status_topic not in answer.text
    assert any("'answer': 'complete'" in message and "expired_phases=[]" in message for message in caplog.messages)


@pytest.mark.parametrize("owner_documented", [False, True])
def test_saved_assessment_allows_recovery_of_a_separate_copyright_question(owner_documented):
    from thndr_compliance.agent import run_assessment

    quote = "You may redistribute the model weights under these terms and conditions."
    notice = "Copyright (c) 2024 Sample Authors."
    owner_topic = "identify the copyright owner"
    question = f"Quote the redistribution terms and conditions from the license and {owner_topic}."
    license_text = f"{quote}\n{notice}" if owner_documented else quote
    with repo_transport(objective=True, extra_documents={"LICENSE": license_text}) as transport:
        github = GitHubClient(transport)
        tools = EvidenceTools(github, SNAPSHOT)
        report = run_assessment(github, SNAPSHOT, None, tools=tools)
        tools.begin_turn(chat=True)
        tools.catalog.read("LICENSE")
        hit = next(hit for hit in tools.catalog.search_cached("redistribute", limit=4) if hit.path == "LICENSE")

        if owner_documented:
            repaired = ModelReply(json.dumps({"status": "answer", "parts": [{
                "text": "The copyright notice names Sample Authors.",
                "topic": "copyright owner",
                "citations": [{"evidence_id": hit.evidence_id, "start_line": 2, "end_line": 2}],
            }]}))
        else:
            repaired = ModelReply(json.dumps({"status": "unverified", "unanswered": [owner_topic]}))
        model = ScriptedModel([ModelReply("Unreadable draft."), repaired, approvals(True, True)])
        answer = ask(model, tools, question, report=report)

    assert not answer.findings
    assert [bool(available) for _, available in model.requests] == [True, False, False]
    assert owner_topic in model.requests[1][0][-1].content
    assert quote in [citation.quote for citation in answer.citations]
    if owner_documented:
        assert notice in [citation.quote for citation in answer.citations]
        assert "Sample Authors" in answer.text
        assert owner_topic not in answer.text
        assert answer.coverage == "complete"
    else:
        assert owner_topic in answer.text
        assert answer.coverage == "partial"
