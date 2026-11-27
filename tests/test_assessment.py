import base64
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from thndr_compliance.assessment import check_readme
from thndr_compliance.github import GitHubClient

REPO = "https://github.com/openai/whisper"
COMMIT = "b" * 40


def github_fixture(readme_status=200, text="# Whisper", *, encoding="base64"):
    def respond(request):
        if request.url.path.endswith("/whisper"):
            return httpx.Response(
                200,
                json={"full_name": "openai/whisper", "default_branch": "main", "private": False},
            )
        if "/commits/" in request.url.path:
            return httpx.Response(200, json={"sha": COMMIT})
        if request.url.path.endswith("/license"):
            return httpx.Response(200, json={"type": "file", "path": "LICENSE", "license": {"spdx_id": "MIT"}})
        if "/contents/" in request.url.path:
            return httpx.Response(404)
        assert request.url.path.endswith("/readme")
        return httpx.Response(
            readme_status,
            json={
                "type": "file",
                "path": "README.md",
                "encoding": encoding,
                "content": base64.b64encode(text.encode()).decode(),
            },
        )

    return httpx.Client(transport=httpx.MockTransport(respond))


@pytest.mark.parametrize(
    ("http_status", "text", "expected_status", "expected_reason"),
    [
        (200, "\n# Whisper", "PASS", "contains non-whitespace text"),
        (200, " \n\t", "FAIL", "only whitespace"),
        (404, "", "FAIL", "No repository README was found"),
        (429, "", "UNKNOWN", "rate limit"),
    ],
)
def test_documentation_control_status(http_status, text, expected_status, expected_reason):
    with github_fixture(http_status, text) as transport:
        snapshot, finding = check_readme(GitHubClient(transport), REPO)

    assert snapshot.commit_sha == COMMIT
    assert finding.status == expected_status
    assert expected_reason in finding.explanation
    if expected_status == "PASS":
        assert finding.excerpt == "# Whisper"
        assert finding.source_url == f"{REPO}/blob/{COMMIT}/README.md#L2"


def test_an_unreadable_readme_produces_unknown():
    with github_fixture(encoding="none") as transport:
        _, finding = check_readme(GitHubClient(transport), REPO)

    assert finding.status == "UNKNOWN"
    assert finding.source_url is None


def test_one_letter_readme_meets_the_nonempty_criterion():
    with github_fixture(text="a") as transport:
        _, finding = check_readme(GitHubClient(transport), REPO)

    assert finding.status == "PASS"
    assert finding.excerpt == "a"
    assert finding.source_url == f"{REPO}/blob/{COMMIT}/README.md#L1"


def test_streamlit_inspector_displays_the_selected_finding(monkeypatch):
    from thndr_compliance import report_pdf

    pdf_runs = []
    original_render = report_pdf.render_pdf

    def recording_render(result):
        pdf_runs.append(result)
        return original_render(result)

    monkeypatch.setattr(report_pdf, "render_pdf", recording_render)

    @contextmanager
    def fake_github_client():
        with github_fixture() as transport:
            yield GitHubClient(transport)

    @contextmanager
    def offline_model():
        yield None

    monkeypatch.setattr("thndr_compliance.github.open_github_client", fake_github_client)
    monkeypatch.setattr("thndr_compliance.llm.model_client_from_env", offline_model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.text_input[0].set_value(REPO)
    app.button[0].click().run()

    assert not app.exception
    assert any("PASS" in alert.value for alert in app.success)
    assert any(COMMIT in caption.value for caption in app.caption)
    [source] = app.get("link_button")
    assert source.proto.url == f"{REPO}/blob/{COMMIT}/README.md#L1"
    assert app.radio(key="assessment_control").options == [
        "Documentation · PASS", "Licensing · PASS", "Model Documentation · UNKNOWN",
        "AI Transparency · UNKNOWN", "Security · FAIL",
    ]

    app.radio(key="assessment_control").set_value("Licensing").run()

    assert not app.exception
    [license_source] = app.get("link_button")
    assert license_source.proto.url == f"{REPO}/blob/{COMMIT}/LICENSE"
    assert [tab.label for tab in app.tabs] == ["Finding", "Evidence coverage"]
    assert [button.proto.label for button in app.get("download_button")] == [
        "Download Markdown report", "Download PDF",
    ]
    assert pdf_runs == [app.session_state["assessment_result"]]
    first = pdf_runs[0]
    next(button for button in app.button if button.label == "Retry at this commit").click().run()
    assert not app.exception
    assert len(pdf_runs) == 2 and pdf_runs[1] is app.session_state["assessment_result"]
    assert pdf_runs[1].snapshot == first.snapshot


@pytest.mark.parametrize(
    ("spdx_id", "expected_status"),
    [("MIT", "PASS"), ("Apache-2.0", "PASS"), ("GPL-3.0", "FAIL"), ("NOASSERTION", "UNKNOWN")],
)
def test_license_rubric(spdx_id, expected_status):
    from thndr_compliance.assessment import assess_license
    from thndr_compliance.github import LicenseEvidence, RepositorySnapshot, parse_repository_url

    snapshot = RepositorySnapshot(parse_repository_url(REPO), "main", COMMIT)
    finding = assess_license(snapshot, LicenseEvidence("LICENSE", spdx_id))

    assert finding.status == expected_status
    assert finding.source_url == f"{REPO}/blob/{COMMIT}/LICENSE"


def test_missing_license_and_policy_are_failed_controls():
    from thndr_compliance.assessment import assess_license, assess_security
    from thndr_compliance.github import RepositorySnapshot, parse_repository_url

    snapshot = RepositorySnapshot(parse_repository_url(REPO), "main", COMMIT)
    for finding in (assess_license(snapshot, None), assess_security(snapshot, None)):
        assert finding.status == "FAIL"
        assert finding.remediation


@pytest.mark.parametrize(
    ("text", "expected_status", "anchor"),
    [
        ("# Security\nReport security vulnerabilities through GitHub Security Advisories.", "PASS", "#L2"),
        ("# Security\nPlease report vulnerabilities via email.", "UNKNOWN", ""),
        ("# Reporting a vulnerability\nPlease contact security@example.org.", "PASS", "#L1-L2"),
        ("# Reporting a vulnerability\nPlease contact us.", "UNKNOWN", ""),
        ("# Reporting a vulnerability\n## Community\nPlease contact community@example.org.", "UNKNOWN", ""),
        ("# Reporting a vulnerability\nDo not contact security@example.org.", "UNKNOWN", ""),
        ("# Reporting vulnerabilities", "UNKNOWN", ""),
        ("Do not report security vulnerabilities publicly.", "UNKNOWN", ""),
        ("Do not open public issues; report vulnerabilities to [security@example.org](mailto:security@example.org).", "PASS", "#L1"),
        ("Vulnerability reporting has been discontinued; see https://example.org/archive for historical records.", "UNKNOWN", ""),
        ("Email the appropriate team to report security vulnerabilities.", "UNKNOWN", ""),
        ("Report vulnerabilities at https://example.org/report. This reporting channel is now closed.", "UNKNOWN", ""),
        ("Report vulnerabilities to security@example.org.\nWe no longer monitor that address.", "UNKNOWN", ""),
        ("We publish security advisories at https://example.org/blog.", "UNKNOWN", ""),
        ("Submit vulnerability reports through [our form](https://example.org/report).", "PASS", "#L1"),
        ("Security vulnerabilities can be reported using GitHub's private vulnerability reporting.", "PASS", "#L1"),
        (" \n", "FAIL", ""),
    ],
)
def test_security_rubric(text, expected_status, anchor):
    from thndr_compliance.assessment import assess_security
    from thndr_compliance.github import DocumentEvidence, RepositorySnapshot, parse_repository_url

    snapshot = RepositorySnapshot(parse_repository_url(REPO), "main", COMMIT)
    finding = assess_security(snapshot, DocumentEvidence(".github/SECURITY.md", text))

    assert finding.status == expected_status
    expected_url = f"{REPO}/blob/{COMMIT}/.github/SECURITY.md"
    assert finding.source_url == f"{expected_url}{anchor}"
    if anchor == "#L1-L2":
        assert finding.excerpt == text


def test_agent_review_is_the_same_in_assessment_markdown_and_pdf(monkeypatch):
    from io import BytesIO

    from pypdf import PdfReader
    from test_agent import ScriptedModel

    from thndr_compliance.llm import ModelReply
    from thndr_compliance.report import render_markdown
    from thndr_compliance.report_pdf import render_pdf

    @contextmanager
    def fake_github_client():
        with github_fixture(text=" ") as transport:
            yield GitHubClient(transport)

    @contextmanager
    def fake_model():
        yield ScriptedModel([
            ModelReply('{"documentation":{"status":"PASS"},"licensing":{"status":"FAIL"},"security":{"status":"PASS"}}'),
            ModelReply("{}"),
        ])

    monkeypatch.setattr("thndr_compliance.github.open_github_client", fake_github_client)
    monkeypatch.setattr("thndr_compliance.llm.model_client_from_env", fake_model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.text_input[0].set_value(REPO)
    app.button[0].click().run()
    assert not app.exception

    result = app.session_state["assessment_result"]
    markdown = render_markdown(result)
    pages = PdfReader(BytesIO(render_pdf(result))).pages
    pdf = " ".join(" ".join(page.extract_text().split()) for page in pages)
    assert "Agent review" not in pages[0].extract_text()
    assert "Agent review" not in markdown.partition("## Scope and methodology")[0]
    assert app.radio(key="assessment_control").options == [
        "Documentation · FAIL", "Licensing · PASS", "Model Documentation · UNKNOWN",
        "AI Transparency · UNKNOWN", "Security · FAIL",
    ]
    for name, _, finding in result.controls:
        if finding.review_note:
            app.radio(key="assessment_control").set_value(name).run()
            assert any(item.value == "**Agent review**" for item in app.markdown)
            assert finding.review_note in [item.value for item in app.text]
            assert f"**Agent review** {finding.review_note}" in markdown
            assert f"Agent review {finding.review_note}" in pdf
