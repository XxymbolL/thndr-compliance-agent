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


def test_streamlit_form_displays_the_documentation_finding(monkeypatch):
    @contextmanager
    def fake_github_client():
        with github_fixture() as transport:
            yield GitHubClient(transport)

    monkeypatch.setattr("thndr_compliance.github.open_github_client", fake_github_client)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.text_input[0].set_value(REPO)
    app.button[0].click().run()

    assert not app.exception
    assert any("PASS" in alert.value for alert in app.success)
    assert COMMIT in app.caption[0].value
    (source,) = app.get("link_button")
    assert source.proto.url == f"{REPO}/blob/{COMMIT}/README.md#L1"
