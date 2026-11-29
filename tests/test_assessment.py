import base64
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from thndr_compliance.assessment import check_objective_controls
from thndr_compliance.github import GitHubClient, parse_repository_url

REPO = "https://github.com/openai/whisper"
COMMIT = "b" * 40


def github_fixture(readme_status=200, text="# Whisper", *, encoding="base64", tree_paths=(), license_text=None):
    def respond(request):
        if request.url.path.endswith("/whisper"):
            return httpx.Response(
                200,
                json={"full_name": "openai/whisper", "default_branch": "main", "private": False},
            )
        if "/commits/" in request.url.path:
            return httpx.Response(200, json={"sha": COMMIT, "commit": {"tree": {"sha": COMMIT}}})
        if "/git/trees/" in request.url.path:
            return httpx.Response(200, json={"sha": COMMIT, "truncated": False, "tree": [
                {"path": path, "type": "blob", "mode": "100644"} for path in ("README.md", *tree_paths)
            ]})
        if request.url.path.endswith("/license"):
            payload = {"type": "file", "path": "LICENSE", "license": {"spdx_id": "MIT"}}
            if license_text is not None:
                payload.update(license={"spdx_id": "NOASSERTION"}, encoding="base64",
                               content=base64.b64encode(license_text.encode()).decode())
            return httpx.Response(200, json=payload)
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
    ("http_status", "text", "encoding", "expected_status", "expected_reason"),
    [
        (200, "\na", "base64", "PASS", "contains non-whitespace text"),
        (200, " \n\t", "base64", "FAIL", "only whitespace"),
        (404, "", "base64", "FAIL", "No repository README was found"),
        (429, "", "base64", "UNKNOWN", "rate limit"),
        (200, "# Whisper", "none", "UNKNOWN", "readable README"),
    ],
)
def test_documentation_control_status(http_status, text, encoding, expected_status, expected_reason):
    with github_fixture(http_status, text, encoding=encoding) as transport:
        github = GitHubClient(transport)
        snapshot = github.resolve(parse_repository_url(REPO))
        (_, _, finding), *_ = check_objective_controls(github, snapshot)

    assert snapshot.commit_sha == COMMIT
    assert finding.status == expected_status
    assert expected_reason in finding.explanation
    if expected_status == "PASS":
        assert finding.excerpt == "a"
        assert finding.source_url == f"{REPO}/blob/{COMMIT}/README.md#L2"


def test_streamlit_inspector_displays_the_selected_finding(monkeypatch):
    from thndr_compliance import report_pdf
    from thndr_compliance.runtime import GatewayError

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

    def offline_model():
        raise GatewayError("Missing LLM configuration: API_KEY.")

    monkeypatch.setattr("thndr_compliance.github.open_github_client", fake_github_client)
    monkeypatch.setattr("thndr_compliance.runtime.agent_runtime_from_env", offline_model)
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
    app.radio(key="assessment_control").set_value("Model Documentation").run()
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


def test_streamlit_pauses_without_publishing_a_report(monkeypatch):
    from thndr_compliance.timing import AssessmentPaused

    @contextmanager
    def fake_github_client():
        with github_fixture() as transport:
            yield GitHubClient(transport)

    from thndr_compliance.agent import run_assessment

    attempts = []

    def pause_once(github, snapshot, *, resume, **kwargs):
        attempts.append((snapshot.commit_sha, resume))
        if not resume:
            raise AssessmentPaused("Assessment paused at the time limit.")
        return run_assessment(github, snapshot, tools=kwargs["tools"], resume=resume)

    monkeypatch.setattr("thndr_compliance.github.open_github_client", fake_github_client)
    monkeypatch.setattr("thndr_compliance.agent.run_assessment", pause_once)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.text_input[0].set_value(REPO)
    app.button[0].click().run()
    assert not app.exception
    assert not app.get("download_button")
    app.button(key="resume_paused_assessment").click().run()
    assert not app.exception
    assert attempts == [(COMMIT, False), (COMMIT, True)]
    assert app.session_state["assessment_result"].snapshot.commit_sha == COMMIT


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


@pytest.mark.parametrize(("text", "status", "line"), [
    ("\nPlease let us know about a vulnerability at security@example.org.", "PASS", 2),
    ("# Security Policy\nTODO", "PASS", 1),
    (" \n", "FAIL", None),
])
def test_security_checks_for_a_nonempty_file(text, status, line):
    from thndr_compliance.assessment import assess_security
    from thndr_compliance.github import DocumentEvidence, RepositorySnapshot, parse_repository_url

    snapshot = RepositorySnapshot(parse_repository_url(REPO), "main", COMMIT)
    finding = assess_security(snapshot, DocumentEvidence(".github/SECURITY.md", text))
    assert finding.status == status
    if status == "PASS":
        assert "nonempty .github/SECURITY.md" in finding.explanation
    assert finding.source_url == snapshot.file_url(".github/SECURITY.md", line=line)


def test_streamlit_shows_control_coverage_and_offers_both_exports(monkeypatch):
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from thndr_compliance.runtime import AgentRuntime

    blocked = "docs/limitations.pdf"
    license_text = "Example Research License\nThe software may be distributed for research use only."

    @contextmanager
    def fake_github_client():
        with github_fixture(text="# Repository\n\nSome limitations apply.", tree_paths=(blocked,),
                            license_text=license_text) as transport:
            yield GitHubClient(transport)

    @contextmanager
    def fake_model():
        def reply(messages, info):
            output = info.output_tools[0]
            fields = output.parameters_json_schema["properties"]
            if "identity" in fields:
                decisions = {"identity": "other", "name": "Example Research License", "citations": [
                    {"evidence_id": "file:LICENSE", "start_line": line, "end_line": line} for line in (1, 2)
                ]}
            elif "accepted" in fields:
                decisions = {"accepted": True}
            else:
                decisions = {} if info.function_tools else {
                    "model_documentation": {"status": "FAIL"}, "ai_transparency": {"status": "FAIL"},
                }
            return ModelResponse(parts=[ToolCallPart(output.name, decisions)])
        with AgentRuntime(FunctionModel(reply)) as model:
            yield model

    monkeypatch.setattr("thndr_compliance.github.open_github_client", fake_github_client)
    monkeypatch.setattr("thndr_compliance.runtime.agent_runtime_from_env", fake_model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.text_input[0].set_value(REPO)
    app.button[0].click().run()
    assert not app.exception

    result = app.session_state["assessment_result"]
    assert [button.proto.label for button in app.get("download_button")] == [
        "Download Markdown report", "Download PDF",
    ]
    assert app.radio(key="assessment_control").options == [
        "Documentation · PASS", "Licensing · FAIL", "Model Documentation · FAIL",
        "AI Transparency · UNKNOWN", "Security · FAIL",
    ]
    for name, _, finding in result.controls:
        app.radio(key="assessment_control").set_value(name).run()
        alerts = [*app.success, *app.warning, *app.error]
        assert any(finding.explanation in alert.value for alert in alerts)
        if name == "Licensing":
            links = [element.proto.url for element in app.get("link_button")]
            for index, citation in enumerate(finding.citations, 1):
                assert citation.source_url == f"{REPO}/blob/{COMMIT}/LICENSE#L{index}"
                assert citation.source_url in links
                assert citation.quote in [element.value for element in app.text]
        if finding.coverage is not None:
            coverage_text = [element.value for element in app.tabs[1].text]
            assert "README.md" in coverage_text
            assert any(blocked in text for text in coverage_text) == (name == "AI Transparency")
