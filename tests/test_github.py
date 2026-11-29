import base64

import httpx
import pytest

from thndr_compliance.github import (
    GitHubClient,
    GitHubError,
    RepositorySnapshot,
    parse_repository_url,
)

COMMIT = "a" * 40


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/OpenAI/Whisper",
        " https://github.com/OpenAI/Whisper.git/ ",
        "https://GITHUB.COM/OpenAI/Whisper/",
    ],
)
def test_accepts_repository_urls(url):
    assert parse_repository_url(url).full_name == "OpenAI/Whisper"


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/openai/whisper",
        "https://github.com.example/openai/whisper",
        "https://user@github.com/openai/whisper",
        "https://github.com:443/openai/whisper",
        "https://github.com/openai/whisper/tree/main",
        "https://github.com/openai/whisper?ref=main",
        "https://github.com/openai/%2e%2e",
        "https://github.com/openai/..",
    ],
)
def test_rejects_invalid_repository_urls(url):
    with pytest.raises(ValueError, match="GitHub repository URL"):
        parse_repository_url(url)


def test_resolves_default_branch_and_pins_readme_to_commit():
    endpoint = "/repos/openai/whisper"
    readme = "  \n# Whisper\n"
    calls = []

    def respond(request):
        calls.append(request.url)
        assert request.url.host == "api.github.com"
        if request.url.path == endpoint:
            return httpx.Response(
                200,
                json={"full_name": "openai/whisper", "default_branch": "release/v1", "private": False},
            )
        if request.url.path == f"{endpoint}/commits/release/v1":
            assert request.url.raw_path.endswith(b"release%2Fv1")
            return httpx.Response(200, json={"sha": COMMIT})
        if request.url.path == f"{endpoint}/readme":
            assert request.url.params["ref"] == COMMIT
            return httpx.Response(
                200,
                json={
                    "type": "file",
                    "path": "docs/Project README.md",
                    "encoding": "base64",
                    "content": base64.b64encode(readme.encode()).decode(),
                    "html_url": "https://example.invalid/ignored",
                },
            )
        raise AssertionError(request.url)

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        client = GitHubClient(transport)
        snapshot = client.resolve(parse_repository_url("https://github.com/openai/whisper"))
        evidence = client.get_readme(snapshot)

    assert snapshot.default_branch == "release/v1"
    assert snapshot.commit_sha == COMMIT
    assert evidence.path == "docs/Project README.md"
    assert evidence.text == readme
    assert snapshot.file_url(evidence.path, line=2) == (
        f"https://github.com/openai/whisper/blob/{COMMIT}/docs/Project%20README.md#L2"
    )
    assert len(calls) == 3


@pytest.mark.parametrize("size", [1_000_000, 1_000_001])
def test_large_review_document_byte_limit_preserves_other_reads(size):
    path = "docs/overview.md"
    data = ("界" * (size // 3) + " " * (size % 3)).encode()

    def respond(request):
        assert request.url.params["ref"] == COMMIT
        name = "README.md" if request.url.path.endswith("/readme") else path
        return httpx.Response(200, json={
            "type": "file", "path": name, "encoding": "base64",
            "size": size, "content": base64.b64encode(data).decode(),
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        github = GitHubClient(transport)
        snapshot = RepositorySnapshot(parse_repository_url("https://github.com/example/research"), "main", COMMIT)
        with pytest.raises(GitHubError, match="evidence size limit"):
            github.get_file(snapshot, path)
        if size <= 1_000_000:
            assert github.get_readme(snapshot).text.encode() == data
            assert github.get_file(snapshot, path, max_bytes=1_000_000).text.encode() == data
        else:
            with pytest.raises(GitHubError, match="evidence size limit"):
                github.get_readme(snapshot)
            with pytest.raises(GitHubError, match="evidence size limit"):
                github.get_file(snapshot, path, max_bytes=1_000_000)


@pytest.mark.parametrize("commit_status", [200, 404])
def test_readme_not_found_is_confirmed_against_the_pinned_commit(commit_status):
    def respond(request):
        if request.url.path.endswith("/readme"):
            return httpx.Response(404)
        assert request.url.path.endswith(f"/commits/{COMMIT}")
        return httpx.Response(commit_status, json={"sha": COMMIT})

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        github = GitHubClient(transport)
        snapshot = RepositorySnapshot(
            parse_repository_url("https://github.com/openai/whisper"), "main", COMMIT
        )
        if commit_status == 200:
            assert github.get_readme(snapshot) is None
        else:
            with pytest.raises(GitHubError, match="could not be confirmed"):
                github.get_readme(snapshot)


def test_private_repository_cannot_be_assessed_even_with_access():
    def respond(_request):
        return httpx.Response(
            200, json={"full_name": "openai/whisper", "default_branch": "main", "private": True}
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        with pytest.raises(GitHubError, match="Only public"):
            GitHubClient(transport).resolve(
                parse_repository_url("https://github.com/openai/whisper")
            )


@pytest.mark.parametrize("missing_metadata", [False, True])
def test_license_reads_unidentified_candidate_at_the_same_revision(missing_metadata):
    def respond(request):
        assert request.url.params["ref"] == COMMIT
        if request.url.path.endswith("/license"):
            if missing_metadata:
                return httpx.Response(404)
            return httpx.Response(200, json={"type": "file", "path": "COPYING", "license": {"spdx_id": "NOASSERTION"}})
        if request.url.path.endswith("/contents"):
            return httpx.Response(200, json=[{"type": "file", "path": "COPYING"}])
        assert request.url.path.endswith("/contents/COPYING")
        return httpx.Response(200, json={
            "type": "file", "path": "COPYING", "encoding": "base64", "content": "TUlUIExpY2Vuc2U=",
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        snapshot = RepositorySnapshot(
            parse_repository_url("https://github.com/openai/whisper"), "main", COMMIT
        )
        license_evidence = GitHubClient(transport).get_license(snapshot)

    assert license_evidence.path == "COPYING"
    assert license_evidence.document.text == "MIT License"


def test_license_lists_conflicting_root_candidates():
    from thndr_compliance.assessment import assess_license

    def respond(request):
        assert request.url.params["ref"] == COMMIT
        if request.url.path.endswith("/license"):
            return httpx.Response(404)
        assert request.url.path.endswith("/contents")
        return httpx.Response(200, json=[{"type": "file", "path": path} for path in ("LICENSE-MIT", "COPYING")])

    snapshot = RepositorySnapshot(parse_repository_url("https://github.com/openai/whisper"), "main", COMMIT)
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        finding = assess_license(snapshot, GitHubClient(transport).get_license(snapshot))

    assert finding.status == "FAIL"
    assert "COPYING, LICENSE-MIT" in finding.explanation
    assert finding.source_url.endswith(f"/tree/{COMMIT}")


def test_security_uses_repo_paths_in_precedence_order():
    paths = []

    def respond(request):
        assert request.url.params["ref"] == COMMIT
        paths.append(request.url.path)
        if request.url.path.endswith("/.github/SECURITY.md"):
            return httpx.Response(404)
        assert request.url.path.endswith("/contents/SECURITY.md")
        return httpx.Response(200, json={
            "type": "file",
            "path": "SECURITY.md",
            "encoding": "base64",
            "content": base64.b64encode(b"Report vulnerabilities by email.").decode(),
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        snapshot = RepositorySnapshot(
            parse_repository_url("https://github.com/openai/whisper"), "main", COMMIT
        )
        evidence = GitHubClient(transport).get_security_policy(snapshot)

    assert evidence.path == "SECURITY.md"
    assert paths == [
        "/repos/openai/whisper/contents/.github/SECURITY.md",
        "/repos/openai/whisper/contents/SECURITY.md",
    ]


def test_recursive_tree_allows_more_time_to_download():
    repository = parse_repository_url("https://github.com/example/research")
    snapshot = RepositorySnapshot(repository, "main", COMMIT, COMMIT)

    def respond(request):
        assert request.url.params["recursive"] == "1"
        assert request.extensions["timeout"]["read"] == 30
        return httpx.Response(200, json={"sha": COMMIT, "truncated": False, "tree": []})

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        assert GitHubClient(transport).list_files(snapshot).complete


def test_github_deadline_cancels_resolution():
    import asyncio
    from time import monotonic

    from thndr_compliance.timing import request_until

    cancelled = []

    async def stall(request):
        try:
            await asyncio.sleep(2)
        except asyncio.CancelledError:
            cancelled.append(request.url.path)
            raise

    repository = parse_repository_url("https://github.com/example/research")
    with asyncio.Runner() as runner:
        transport = httpx.AsyncClient(transport=httpx.MockTransport(stall))
        try:
            github = GitHubClient(transport, runner=runner)
            with request_until(monotonic() + 0.15), pytest.raises(GitHubError, match="did not respond in time"):
                github.resolve(repository)
        finally:
            runner.run(transport.aclose())
    assert cancelled == ["/repos/example/research"]


def test_timed_out_github_read_retries_once_at_the_same_revision():
    attempts = []
    snapshot = RepositorySnapshot(parse_repository_url("https://github.com/example/research"), "main", COMMIT)

    def respond(request):
        attempts.append(request.url)
        if len(attempts) == 1:
            raise httpx.ReadTimeout("Transient read timeout", request=request)
        return httpx.Response(200, json={
            "type": "file", "path": "README.md", "encoding": "base64",
            "content": base64.b64encode(b"# Project").decode(),
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        evidence = GitHubClient(transport).get_file(snapshot, "README.md")

    assert evidence.text == "# Project"
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert attempts[1].params["ref"] == COMMIT


@pytest.mark.parametrize(("dotenv", "authorization"), [
    (None, None),
    ("", None),
    ('GITHUB_TOKEN=""\n', None),
    ('GITHUB_TOKEN="  "\n', None),
    ('GITHUB_TOKEN="test-token"\n', "Bearer test-token"),
])
def test_github_client_authentication_from_dotenv(tmp_path, monkeypatch, dotenv, authorization):
    from thndr_compliance.github import open_github_client

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    if dotenv is not None:
        (tmp_path / ".env").write_text(dotenv)

    def respond(request):
        assert request.headers.get("Authorization") == authorization
        if request.url.path.endswith("/commits/main"):
            return httpx.Response(200, json={"sha": COMMIT})
        return httpx.Response(200, json={
            "full_name": "example/research", "private": False, "default_branch": "main",
        })

    class MockClient(httpx.AsyncClient):
        def __init__(self, **options):
            super().__init__(transport=httpx.MockTransport(respond), **options)

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    with open_github_client() as github:
        snapshot = github.resolve(parse_repository_url("https://github.com/example/research"))
    assert snapshot.commit_sha == COMMIT
