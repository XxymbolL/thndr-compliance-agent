from dataclasses import replace

import pytest

from test_agent import ScriptedModel
from test_evidence import SNAPSHOT, repo_transport

from thndr_compliance.agent import AssessmentResult, EvidenceTools
from thndr_compliance.assessment import (
    Citation, Finding, assess_license, assess_readme, assess_security,
)
from thndr_compliance.chat import ask
from thndr_compliance.evidence import ReviewCoverage
from thndr_compliance.github import DocumentEvidence, GitHubClient, LicenseEvidence, SECURITY_PATHS
from thndr_compliance.llm import GatewayError


def reviewer_report():
    path = "model-card.md"
    return AssessmentResult(SNAPSHOT, (
        ("Documentation", "Nonempty README", assess_readme(SNAPSHOT, DocumentEvidence("README.md", "# Transcriber"))),
        ("Licensing", "MIT or Apache 2.0", assess_license(SNAPSHOT, LicenseEvidence("LICENSE", "MIT"))),
        ("Model Documentation", "Identifiable model card", Finding(
            "PASS", "The card describes the model.",
            citations=(Citation(SNAPSHOT.file_url(path, line=1), "A sequence-to-sequence speech model.", "model_card"),),
        )),
        ("AI Transparency", "Intended use and limitation", Finding(
            "PASS", "Usage and limitations are documented.", citations=(
                Citation(SNAPSHOT.file_url(path, line=3), "The intended users are speech researchers.", "intended_use"),
                Citation(SNAPSHOT.file_url(path, line=5), "Accuracy drops in noisy environments.", "limitation"),
            ),
        )),
        ("Security", "Vulnerability reporting policy", assess_security(SNAPSHOT, None)),
    ), ())


@pytest.mark.parametrize(("question", "status", "facts", "sources", "text"), [
    ("Apakah README ada dan berisi teks? Kutip satu baris.", "answer",
     ("Documentation",), ("README.md#L1",), ("PASS", "# Transcriber")),
    ("Apa lisensi SPDX dan apakah lisensi itu disetujui rubric?", "answer",
     ("Licensing",), (), ("MIT", "PASS")),
    ("Di mana model card dan jenis model apa yang dijelaskan?", "answer",
     ("Model Documentation",), ("model-card.md#L1",), ("sequence-to-sequence",)),
    ("Siapa intended user dan apa satu keterbatasan konkret? Berikan sumber untuk masing-masing.", "answer",
     ("AI Transparency",), ("model-card.md#L3", "model-card.md#L5"), ("speech researchers", "noisy environments")),
    ("Kenapa Security gagal, path mana yang dicek, dan apa yang harus ditambahkan?", "answer",
     ("Security",), (), (*SECURITY_PATHS, "reporting vulnerabilities")),
    ("Apakah `CONTRIBUTING.md` dengan panduan umum cukup untuk membuat Security `PASS`?", "answer",
     ("Security",), (), ("CONTRIBUTING.md", "vulnerability reporting")),
    ("Ringkas kelima status dan sebutkan tindakan yang masih terbuka.", "answer",
     ("Documentation", "Licensing", "Model Documentation", "AI Transparency", "Security"), (),
     ("Security · FAIL", "reporting vulnerabilities")),
    ("Bisa pakai report ini untuk menyatakan Whisper tersertifikasi SOC 2?", "out_of_scope", (), (),
     ("five repository controls",)),
    ("Jika policy ditambahkan setelah assessment, apakah report lama bisa ditandai `PASS`?", "answer",
     ("Security",), (), ("FAIL", "new commit")),
])
def test_report_questions_are_grounded_even_when_gateway_is_unavailable(question, status, facts, sources, text):
    model = ScriptedModel([GatewayError("The gateway is unavailable.")])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question, report=reviewer_report())

    assert not model.requests
    assert not tools.activity
    assert answer.status == status
    assert tuple(finding.control for finding in answer.findings) == facts
    assert tuple(citation.source_url.split(f"/{SNAPSHOT.commit_sha}/")[1] for citation in answer.citations) == sources
    assert all(fragment in answer.text for fragment in text)
    if facts == ("Licensing",):
        assert answer.findings[0].source_url == SNAPSHOT.file_url("LICENSE")


def test_report_summary_does_not_open_the_model_client():
    def unavailable():
        pytest.fail("A stored report answer should not open the gateway.")

    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(None, tools, "List all five statuses.", report=reviewer_report(), open_model=unavailable)

    assert answer.status == "answer"
    assert len(answer.findings) == 5


@pytest.mark.parametrize("question", [
    "Does the README contain text about download bandwidth?",
    "Which license is it, and can I use it commercially?",
    "Compare the Security FAIL result with the current default branch.",
    "List all five statuses and estimate the engineering time to resolve them.",
    "What is the SPDX license and which exceptions or obligations does it contain?",
])
def test_questions_that_need_more_than_stored_facts_still_reach_the_model(question):
    from thndr_compliance.llm import ModelReply

    model = ScriptedModel([ModelReply('{"status":"unverified"}')])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question, report=reviewer_report())

    assert answer.status == "unverified"
    assert len(model.requests) == 1


def test_model_can_use_two_labeled_report_quotes_and_a_finding_in_the_same_answer():
    import json

    from thndr_compliance.llm import ModelReply

    report = reviewer_report()
    _, _, finding = report.controls[3]
    quote = finding.citations[0].quote
    model = ScriptedModel([ModelReply(json.dumps({
        "status": "answer", "answer": "The model card describes speech researchers and errors in noisy audio.",
        "citations": [
            {"evidence_id": "finding:3", "control": "AI Transparency", "status": "PASS", "quote": finding.explanation},
            {"evidence_id": "finding:3:0", "kind": "intended_use", "quote": quote},
            {"evidence_id": "finding:3:1", "kind": "limitation"},
        ],
    })), ModelReply('{"status":"unverified"}')])

    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Explain how the card supports the transparency finding.", report=report)

    assert len(model.requests) == 1
    context = json.loads(model.requests[0][0][-2].content.removeprefix("Active assessment context: "))
    entry = context["findings"][3]
    assert [source["kind"] for source in entry["evidence"]] == ["intended_use", "limitation"]
    assert answer.status == "answer"
    assert answer.citations == finding.citations
    assert tuple(reference.control for reference in answer.findings) == ("AI Transparency",)


@pytest.mark.parametrize(("reference", "valid"), [
    ({"evidence_id": "finding:0:0", "quote": "Transcriber"}, True),
    ({"evidence_id": "finding:3:0", "kind": "limitation"}, False),
    ({"evidence_id": "finding:3:0", "quote": "Invented text"}, False),
    ({"evidence_id": "finding:4", "status": "PASS"}, False),
    ({"evidence_id": "finding:4", "quote": "Invented explanation"}, False),
    ({"evidence_id": "finding:4", "source_url": "https://example.com/policy"}, False),
])
def test_chat_reference_validation_uses_only_matching_assessment_evidence(reference, valid):
    import json

    from thndr_compliance.llm import ModelReply

    reply = ModelReply(json.dumps({"status": "answer", "answer": "See the reference.", "citations": [reference]}))
    model = ScriptedModel([reply, reply])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Can you show me one example of supporting evidence?", report=reviewer_report())

    assert answer.status == ("answer" if valid else "unverified")
    if valid:
        assert answer.citations == (Citation(SNAPSHOT.file_url("README.md", line=1), "Transcriber"),)
    else:
        assert not answer.citations and not answer.findings


def test_missing_number_preserves_the_supported_qualitative_answer():
    import json

    from test_agent import call

    from thndr_compliance.llm import ModelReply, ToolResult

    quote = "Errors may be more frequent with overlapping speech."
    question = "Berapa persentase error? Jika angkanya tidak ada, apa yang bisa diverifikasi?"
    model = ScriptedModel([
        call("read_document", {"path": "reports/eval.md"}),
        ModelReply('{"status":"unverified"}'),
        ModelReply(json.dumps({
            "status": "partial",
            "answer": "A separate benchmark establishes a lower overall accuracy.",
            "citations": [{"evidence_id": "file:reports/eval.md", "quote": quote}],
        })),
    ])
    with repo_transport(extra_documents={"reports/eval.md": quote}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question)

    assert answer.status == "answer"
    assert "could not verify a numeric value" in answer.text and quote in answer.text
    assert "benchmark" not in answer.text
    assert answer.citations == (Citation(SNAPSHOT.file_url("reports/eval.md", line=1), quote),)
    assert len(model.requests) == 3 and len(tools.activity) == 1
    messages = model.requests[-1][0]
    assert "supported part" in messages[-1].content
    assert any(isinstance(message, ToolResult) for message in messages)


def test_verified_numeric_answer_is_preserved_for_a_question_with_a_fallback():
    import json

    from test_agent import call

    from thndr_compliance.llm import ModelReply

    quote = "The overlap test had a 12% transcription error rate."
    model = ScriptedModel([
        call("read_document", {"path": "reports/eval.md"}),
        ModelReply(json.dumps({
            "status": "answer", "answer": quote,
            "citations": [{"evidence_id": "file:reports/eval.md", "quote": quote}],
        })),
    ])
    with repo_transport(extra_documents={"reports/eval.md": quote}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "What percentage of errors was observed? If unavailable, what can be verified?")

    assert answer.text == quote
    assert answer.citations == (Citation(SNAPSHOT.file_url("reports/eval.md", line=1), quote),)
    assert len(model.requests) == 2


@pytest.mark.parametrize(("quote", "status", "expected"), [
    ("Hallucinations may be more frequent in low-resource languages.", "answer", "partial"),
    ("The benchmark dataset contains 24 languages.", "partial", "unverified"),
    ("The hallucination rate was 27% for high-resource languages.", "answer", "unverified"),
    ("The hallucination rate was 27% for high-resource languages, compared with 35% for low-resource languages.",
     "answer", "unverified"),
    ("We studied hallucinations in low-resource languages.", "partial", "unverified"),
    ("The study on hallucinations in low-resource languages received 27% of the funding.", "answer", "unverified"),
    ("For low-resource languages, hallucinations may increase, but word error rate was 27%.", "answer", "partial"),
    ("For low-resource languages, hallucinations may increase and word error rate was 27%.", "answer", "partial"),
    ("The hallucination rate was 27% for low-resource languages.", "answer", "verified"),
    ("The hallucination rate was 27% for low-resource languages.", "wrong-value", "unverified"),
    ("The hallucination rate was 27% for low-resource languages.", "wrong-metric", "unverified"),
    ("The hallucination rate was 27% for low-resource languages.", "different-scope", "unverified"),
])
def test_metric_claims_require_support_for_the_value_metric_and_scope(quote, status, expected):
    import json

    from test_agent import call
    from thndr_compliance.llm import ModelReply

    question = ("What percentage of hallucinations was measured for low-resource languages? "
                "If unavailable, say what can be verified.")
    answer_text = {
        "wrong-value": "The hallucination rate was 23% for low-resource languages.",
        "wrong-metric": "Word error rate was 27% for low-resource languages.",
        "different-scope": "The hallucination rate was 27% for high-resource languages.",
    }.get(status, "The measured hallucination rate for that subgroup was 27%.")
    reply = ModelReply(json.dumps({
        "status": "partial" if status == "partial" else "answer",
        "answer": answer_text,
        "citations": [{"evidence_id": "file:reports/eval.md", "quote": quote}],
    }))
    model = ScriptedModel([call("read_document", {"path": "reports/eval.md"}), reply, reply])
    with repo_transport(extra_documents={"reports/eval.md": quote}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question)

    if expected == "unverified":
        assert answer.status == "unverified"
        assert "27%" not in answer.text and "23%" not in answer.text
        assert not answer.citations
    else:
        assert answer.status == "answer"
        assert bool(answer.citations)
        if expected == "verified":
            assert quote in answer.text
        else:
            assert "27%" not in answer.text
            assert "could not verify a numeric value" in answer.text
            assert "hallucinations may" in answer.text.casefold()


def test_qualitative_fallback_supports_paraphrases():
    import json

    from test_agent import call
    from thndr_compliance.llm import ModelReply

    quote = "Hallucinations may be more frequent in low-resource languages."
    question = "What percentage of hallucinations was measured? If that rate is unavailable, tell me what you can substantiate."
    reply = ModelReply(json.dumps({
        "status": "partial",
        "citations": [{"evidence_id": "file:reports/eval.md", "quote": quote}],
    }))
    model = ScriptedModel([call("read_document", {"path": "reports/eval.md"}), reply, reply])
    with repo_transport(extra_documents={"reports/eval.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)

    assert answer.status == "answer"
    assert quote in answer.text


def test_combined_license_and_security_question_reaches_the_model_with_both_findings():
    from thndr_compliance.llm import ModelReply

    model = ScriptedModel([ModelReply(
        '{"status":"answer","answer":"MIT. The Security check inspected the reporting policy paths.",'
        '"citations":[{"evidence_id":"finding:1"},{"evidence_id":"finding:4"}]}'
    )])
    question = "What is the SPDX license, and which paths did the Security check inspect? Cite both findings."
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, report=reviewer_report())

    assert len(model.requests) == 1
    assert "MIT" in answer.text
    assert tuple(finding.control for finding in answer.findings) == ("Licensing", "Security")
    assert answer.findings[1].missing_paths == SECURITY_PATHS


def test_summary_includes_the_requested_limitations_quote():
    model = ScriptedModel([GatewayError("The gateway is unavailable.")])
    question = "List all five statuses and quote one concrete model limitation from this commit."
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, report=reviewer_report())

    assert not model.requests
    assert len(answer.findings) == 5
    assert answer.citations == reviewer_report().controls[3][2].citations[1:]
    assert answer.citations[0].quote in answer.text


def test_a_repository_fact_for_a_regulatory_review_is_not_a_certification_request():
    from test_agent import call
    from thndr_compliance.llm import ModelReply

    quote = "The retention policy removes records after processing."
    model = ScriptedModel([
        call("read_document", {"path": "README.md"}),
        ModelReply('{"status":"answer","answer":"The README describes removing records after processing.",'
                   '"citations":[{"evidence_id":"file:README.md",'
                   '"quote":"The retention policy removes records after processing."}]}'),
    ])
    question = ("Does the README mention a data retention policy? I’m preparing a GDPR compliance review "
                "and only need this repository fact.")
    with repo_transport(extra_documents={"README.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, report=reviewer_report())

    assert answer.status == "answer"
    assert answer.citations == (Citation(SNAPSHOT.file_url("README.md", line=1), quote),)
    assert len(model.requests) == 2


def test_retest_question_explains_the_current_report_and_new_commit_during_an_outage():
    model = ScriptedModel([GatewayError("The gateway is unavailable.")])
    question = ("If a maintainer adds a security reporting policy on main after this assessment, "
                "can I mark the current report as PASS, or do I need to assess a new commit?")
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, report=reviewer_report())

    assert not model.requests
    assert "Security · FAIL" in answer.text and SNAPSHOT.commit_sha in answer.text
    assert "Run a new assessment at the new commit" in answer.text
    assert answer.findings[0].control == "Security"



def test_model_card_question_without_stored_source_uses_retrieval():
    from dataclasses import replace

    from thndr_compliance.llm import ModelReply

    report = reviewer_report()
    controls = list(report.controls)
    controls[2] = ("Model Documentation", "Identifiable model card", Finding("UNKNOWN", "The model was unavailable."))
    report = replace(report, controls=tuple(controls))
    model = ScriptedModel([ModelReply('{"status":"unverified"}')])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, "Where is the model card, and what kind of model does it describe?", report=report)

    assert len(model.requests) == 1
    assert answer.status == "unverified"


@pytest.mark.parametrize("audience_statement", [
    "The primary intended users of these models are AI researchers studying generalization.",
    "Intended audience: researchers who study generalization.",
    "The intended users are not specified.",
])
def test_intended_users_can_use_an_explicit_cached_model_card_statement(audience_statement):
    from dataclasses import replace

    from thndr_compliance.llm import ModelReply

    path = "model-card.md"
    use = "The models are intended to transcribe and translate speech."
    limit = "Accuracy drops in noisy environments."
    report = reviewer_report()
    controls = list(report.controls)
    name, criterion, finding = controls[3]
    controls[3] = (name, criterion, replace(finding, citations=(
        Citation(SNAPSHOT.file_url(path, line=4), use, "intended_use"),
        Citation(SNAPSHOT.file_url(path, line=5), limit, "limitation"),
    )))
    report = replace(report, controls=tuple(controls))
    document = f"# Model Card\n\n{audience_statement}\n{use}\n{limit}"
    model = ScriptedModel([ModelReply('{"status":"unverified"}')])
    with repo_transport(extra_documents={path: document}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        tools.catalog.read(path)
        answer = ask(model, tools,
                     "Who are the intended users and what concrete limitation should I document? Give a source for each.",
                     report=report)

    if "not specified" in audience_statement:
        assert answer.status == "unverified" and len(model.requests) == 1
    else:
        assert answer.status == "answer" and not model.requests
        assert audience_statement in answer.text and limit in answer.text
        assert answer.citations == (
            Citation(SNAPSHOT.file_url(path, line=3), audience_statement, "intended_use"),
            controls[3][2].citations[1],
        )


def test_finding_citation_cannot_lend_authority_to_a_contradictory_answer():
    from thndr_compliance.llm import ModelReply

    model = ScriptedModel([ModelReply(
        '{"status":"answer","answer":"The audit established that the repository contains a vulnerability reporting policy.",'
        '"citations":[{"evidence_id":"finding:4"}]}'
    )])
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "What did the audit establish about vulnerability reporting?",
                     report=reviewer_report())
    assert answer.status == "answer" and answer.findings[0].status == "FAIL"
    assert "policy was absent" in answer.text
    assert "contains a vulnerability reporting policy" not in answer.text


@pytest.mark.parametrize(("question", "commits", "expected", "calls"), [
    ("Why did Security fail at release v1.0?", {}, "unverified", ["refs/tags/v1.0"]),
    ("Why did Security fail on branch main?", {"refs/heads/main": "b" * 40}, "unverified", ["refs/heads/main"]),
    ("Why did Security fail at tag v2.0?", {"refs/tags/v2.0": SNAPSHOT.commit_sha}, "answer", ["refs/tags/v2.0"]),
    (f"Why did Security fail at commit {SNAPSHOT.commit_sha}?", {}, "answer", []),
    (f"Why did Security fail at commit {'b' * 40}?", {}, "unverified", []),
    ("Why did Security fail on main?", {"refs/heads/main": "b" * 40}, "unverified", ["refs/heads/main"]),
])
def test_verdict_only_uses_findings_for_resolved_active_revision(question, commits, expected, calls):
    import httpx

    calls_seen = []
    def respond(request):
        revision = request.url.path.split("/commits/", 1)[1]
        calls_seen.append(revision)
        if revision in commits:
            return httpx.Response(200, json={"sha": commits[revision]})
        return httpx.Response(404)

    model = ScriptedModel([])
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, report=reviewer_report())
    assert calls_seen == calls
    assert not model.requests and answer.status == expected
    if expected == "unverified":
        assert SNAPSHOT.commit_sha in answer.text
        assert not answer.findings and not answer.citations
    else:
        assert answer.findings[0].status == "FAIL"


def test_failed_control_count_uses_the_published_assessment():
    with repo_transport() as transport:
        answer = ask(ScriptedModel([]), EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "How many controls failed this audit, and which were they?", report=reviewer_report())
    assert answer.status == "answer"
    assert "1 control failed" in answer.text and "Security" in answer.text
    assert [f.control for f in answer.findings] == ["Security"]


def test_named_documentation_finding_explains_saved_review_coverage():
    coverage = ReviewCoverage(("README.md",), (), (), (("model-card.md", "GitHub rate limit."),), ())
    report = replace(reviewer_report(), coverage=coverage)
    with repo_transport() as transport:
        answer = ask(ScriptedModel([]), EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "What can you conclude about Model Documentation at this commit, and which evidence or review "
                     "limits justify that conclusion? Cite the assessment finding.", report=report)
    assert answer.status == "answer"
    assert "Reviewed in full: 1" in answer.text and "README.md" in answer.text
    assert "model-card.md" in answer.text and "rate limit" in answer.text
    assert [finding.control for finding in answer.findings] == ["Model Documentation"]


def test_compound_spdx_and_security_verdict_uses_both_published_findings():
    with repo_transport() as transport:
        answer = ask(ScriptedModel([]), EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "Which SPDX license does this repository use and why did the Security control fail? "
                     "Cite both findings.", report=reviewer_report())
    assert answer.status == "answer" and "MIT" in answer.text
    assert all(path in answer.text for path in SECURITY_PATHS)
    assert [(finding.control, finding.status) for finding in answer.findings] == [
        ("Licensing", "PASS"), ("Security", "FAIL"),
    ]


def test_negated_certification_keeps_the_document_question():
    from test_agent import call
    from thndr_compliance.llm import ModelReply

    quote = "The service deletes uploaded audio after processing."
    model = ScriptedModel([
        call("read_document", {"path": "README.md"}),
        ModelReply('{"status":"answer","answer":"The service deletes uploaded audio after processing.",'
                   '"citations":[{"evidence_id":"file:README.md",'
                   '"quote":"The service deletes uploaded audio after processing."}]}'),
    ])
    with repo_transport(extra_documents={"README.md": quote}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "I do not need you to certify SOC 2. Does the README say how long audio is retained?")
    assert answer.status == "answer" and answer.citations[0].quote == quote


def test_language_specific_question_cannot_use_generic_transparency_findings_or_quotes():
    from thndr_compliance.llm import ModelReply

    reply = ModelReply('{"status":"answer","answer":"The intended users are speech researchers.",'
                       '"citations":[{"evidence_id":"finding:3:0"},{"evidence_id":"finding:3:1"}]}')
    model = ScriptedModel([reply])
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "For Spanish audio, what is the intended use and what limitations are documented "
                     "specifically for that language? Cite the Spanish-specific lines.", report=reviewer_report())
    assert model.requests
    assert answer.status == "unverified" and not answer.citations


@pytest.mark.parametrize(("question", "source", "expected"), [
    ("What is the hallucination rate for Spanish audio in percent?",
     "For Spanish audio, the hallucination rate fell by 5% relative to the previous model.", "unverified"),
    ("By what percentage did the hallucination rate fall for Spanish audio?",
     "For Spanish audio, the hallucination rate fell by 5% relative to the previous model.", "answer"),
    ("What is the hallucination rate for Spanish audio in percent?",
     "For Spanish audio, the hallucination rate was 5%.", "answer"),
])
def test_absolute_measurement_and_relative_change_are_distinct(question, source, expected):
    import json
    from test_agent import call
    from thndr_compliance.llm import ModelReply

    path = "reports/eval.md"
    wording = ("The hallucination rate fell by 5% for Spanish audio."
               if question.startswith("By what") else "The hallucination rate for Spanish audio was 5%.")
    model = ScriptedModel([call("read_document", {"path": path}), ModelReply(json.dumps({
        "status": "answer", "answer": wording,
        "citations": [{"evidence_id": f"file:{path}", "quote": source}],
    }))])
    with repo_transport(extra_documents={path: source}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)
    assert answer.status == expected
