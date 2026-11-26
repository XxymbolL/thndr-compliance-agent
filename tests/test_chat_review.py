import pytest

from test_agent import ScriptedModel
from test_evidence import SNAPSHOT, repo_transport

from thndr_compliance.agent import AssessmentResult, EvidenceTools
from thndr_compliance.assessment import (
    Citation, Finding, assess_license, assess_readme, assess_security,
)
from thndr_compliance.chat import ask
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
])
def test_questions_that_need_more_than_stored_facts_still_reach_the_model(question):
    from thndr_compliance.llm import ModelReply

    model = ScriptedModel([ModelReply('{"status":"unverified"}')])
    with repo_transport() as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question, report=reviewer_report())

    assert answer.status == "unverified"
    assert len(model.requests) == 1
