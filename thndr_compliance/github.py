"""Read public repository evidence at a pinned GitHub revision."""

import asyncio
import base64
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from dotenv import dotenv_values

from thndr_compliance.timing import logger, request_seconds

API_ROOT = "https://api.github.com"
REPOSITORY_PATH = re.compile(r"/([A-Za-z0-9-]{1,39})/([A-Za-z0-9_.-]{1,104})/?")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
MAX_DOCUMENT_BYTES = 64 * 1024
MAX_REVIEW_DOCUMENT_BYTES = 1_000_000
SECURITY_PATHS = (".github/SECURITY.md", "SECURITY.md", "docs/SECURITY.md")
LICENSE_PATH = re.compile(r"(?:licen[sc]es?|copying|unlicense)(?:[._-].+)?", re.IGNORECASE)


class GitHubError(RuntimeError):
    """A GitHub retrieval failure that can be displayed to the reviewer."""


class GitHubRateLimit(GitHubError):
    """Further GitHub requests should wait for the rate limit to reset."""


@dataclass(frozen=True)
class Repository:
    owner: str
    name: str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"


@dataclass(frozen=True)
class RepositorySnapshot:
    repository: Repository
    default_branch: str
    commit_sha: str
    tree_sha: str | None = None

    def file_url(self, path: str, *, line: int | None = None) -> str:
        source = f"https://github.com/{self.repository.full_name}/blob/{self.commit_sha}/{quote(path)}"
        return f"{source}#L{line}" if line is not None else source


@dataclass(frozen=True)
class DocumentEvidence:
    path: str
    text: str


@dataclass(frozen=True)
class LicenseEvidence:
    path: str | None
    spdx_id: str | None
    document: DocumentEvidence | None = None
    read_error: str | None = None
    candidates: tuple[str, ...] = ()

    @property
    def identified(self) -> bool:
        return bool(self.spdx_id and self.spdx_id.strip().casefold() not in {"", "none", "noassertion", "other"})


@dataclass(frozen=True)
class FileInventory:
    paths: frozenset[str]
    complete: bool


def parse_repository_url(url: str) -> Repository:
    invalid = "Enter a GitHub repository URL like https://github.com/owner/repo."
    url = url.strip()
    if any(ord(character) < 32 for character in url) or "?" in url or "#" in url:
        raise ValueError(invalid)

    try:
        parts = urlsplit(url)
    except ValueError:
        raise ValueError(invalid) from None
    match = REPOSITORY_PATH.fullmatch(parts.path)
    if parts.scheme != "https" or parts.netloc.lower() != "github.com" or not match:
        raise ValueError(invalid)
    owner, name = match.groups()
    name = name.removesuffix(".git")
    if name in {"", ".", ".."} or len(name) > 100:
        raise ValueError(invalid)
    return Repository(owner, name)


@contextmanager
def open_github_client() -> Iterator["GitHubClient"]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2026-03-10",
    }
    try:
        token = os.environ.get("GITHUB_TOKEN")
        if token is None:
            token = dotenv_values(".env", interpolate=False).get("GITHUB_TOKEN")
    except (OSError, UnicodeError):
        raise GitHubError("Could not read the local GitHub configuration.") from None
    if token and token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"

    with asyncio.Runner() as runner:
        transport = httpx.AsyncClient(headers=headers, timeout=10.0)
        try:
            yield GitHubClient(transport, runner=runner)
        finally:
            runner.run(transport.aclose())


class GitHubClient:
    def __init__(self, transport: httpx.Client | httpx.AsyncClient, *, runner: asyncio.Runner | None = None):
        self._transport = transport
        self._runner = runner

    def resolve(self, repository: Repository) -> RepositorySnapshot:
        endpoint = f"/repos/{repository.full_name}"
        metadata = _payload(self._get(endpoint))
        if metadata.get("private") is True or metadata.get("visibility") in ("private", "internal"):
            raise GitHubError("Only public GitHub repositories can be assessed.")

        name = metadata.get("full_name")
        branch = metadata.get("default_branch")
        if (
            metadata.get("private") is not False
            or not isinstance(name, str)
            or name.casefold() != repository.full_name.casefold()
            or not isinstance(branch, str)
            or not branch.strip()
        ):
            raise GitHubError("GitHub returned incomplete public repository metadata.")

        owner, repo = name.split("/", 1)
        canonical = Repository(owner, repo)
        commit = _payload(self._get(f"{endpoint}/commits/{quote(branch, safe='')}"))
        revision = commit.get("sha")
        if not isinstance(revision, str) or not COMMIT_SHA.fullmatch(revision):
            raise GitHubError("GitHub did not return a valid commit for the default branch.")
        return RepositorySnapshot(canonical, branch, revision, _tree_sha(commit))

    def list_files(self, snapshot: RepositorySnapshot) -> FileInventory:
        endpoint = f"/repos/{snapshot.repository.full_name}"
        tree_sha = snapshot.tree_sha
        if tree_sha is None:
            commit = _payload(self._get(f"{endpoint}/commits/{snapshot.commit_sha}"))
            tree_sha = _tree_sha(commit) if commit.get("sha") == snapshot.commit_sha else None
        if tree_sha is None:
            raise GitHubError("The assessed commit's file tree could not be resolved.")

        payload = _payload(self._get(
            f"{endpoint}/git/trees/{tree_sha}", params={"recursive": "1"}, timeout_seconds=30.0,
        ))
        entries = payload.get("tree")
        truncated = payload.get("truncated")
        if payload.get("sha") != tree_sha or not isinstance(entries, list) or not isinstance(truncated, bool):
            raise GitHubError("GitHub returned an invalid repository file inventory.")

        paths = set()
        for item in entries:
            if not isinstance(item, dict) or item.get("type") not in ("blob", "tree", "commit"):
                raise GitHubError("GitHub returned an invalid repository file inventory.")
            if item.get("type") == "blob" and item.get("mode") != "120000":
                path = item.get("path")
                if not isinstance(path, str) or not _is_file_path(path):
                    raise GitHubError("GitHub returned an invalid path in the repository file inventory.")
                paths.add(path)
        return FileInventory(frozenset(paths), complete=not truncated)

    def get_readme(self, snapshot: RepositorySnapshot) -> DocumentEvidence | None:
        endpoint = f"/repos/{snapshot.repository.full_name}"
        response = self._get(f"{endpoint}/readme", params={"ref": snapshot.commit_sha})
        if response.status_code == 404:
            self._confirm_revision(snapshot, "README")
            return None
        return _document(_payload(response), "README", max_bytes=MAX_REVIEW_DOCUMENT_BYTES)

    def get_license(self, snapshot: RepositorySnapshot) -> LicenseEvidence | None:
        endpoint = f"/repos/{snapshot.repository.full_name}"
        params = {"ref": snapshot.commit_sha}
        response = self._get(f"{endpoint}/license", params=params)
        if response.status_code == 404:
            entries = _response_data(self._get(f"{endpoint}/contents", params=params))
            if not isinstance(entries, list) or len(entries) >= 1000:
                raise GitHubError("The repository root could not be checked for license files.")
            if any(
                not isinstance(item, dict)
                or not isinstance(item.get("path"), str)
                or not _is_file_path(item["path"])
                or "/" in item["path"]
                for item in entries
            ):
                raise GitHubError("GitHub returned an invalid repository root listing.")
            candidates = tuple(sorted({item["path"] for item in entries
                                       if item.get("type", "file") == "file" and LICENSE_PATH.fullmatch(item["path"])}))
            if not candidates:
                return None
            if len(candidates) > 1:
                return LicenseEvidence(None, None, candidates=candidates)
            return self._read_license_candidate(snapshot, candidates[0], None)

        payload = _payload(response)
        path = payload.get("path")
        if payload.get("type") != "file" or not isinstance(path, str) or not _is_file_path(path):
            raise GitHubError("GitHub did not return a valid repository license file.")
        license_info = payload.get("license")
        spdx_id = license_info.get("spdx_id") if isinstance(license_info, dict) else None
        document = None
        if "content" in payload:
            try:
                document = _document(payload, "license")
            except GitHubError:
                # License identity remains available when its text cannot be shared.
                pass
        spdx_id = spdx_id.strip() if isinstance(spdx_id, str) else None
        evidence = LicenseEvidence(path, spdx_id, document)
        if evidence.identified or (document is not None and "\0" not in document.text):
            return evidence
        return self._read_license_candidate(snapshot, path, spdx_id)

    def _read_license_candidate(self, snapshot: RepositorySnapshot, path: str, spdx_id: str | None) -> LicenseEvidence:
        try:
            document = self.get_file(snapshot, path)
            if document is None or "\0" in document.text:
                raise GitHubError("GitHub did not return readable license text at the assessed commit.")
        except GitHubError as error:
            return LicenseEvidence(path, spdx_id, read_error=str(error))
        return LicenseEvidence(path, spdx_id, document)

    def get_file(self, snapshot: RepositorySnapshot, path: str, *,
                 max_bytes: int = MAX_DOCUMENT_BYTES) -> DocumentEvidence | None:
        if not _is_file_path(path):
            raise GitHubError("The requested repository file path is invalid.")
        endpoint = f"/repos/{snapshot.repository.full_name}/contents/{quote(path)}"
        response = self._get(endpoint, params={"ref": snapshot.commit_sha})
        if response.status_code == 404:
            return None
        document = _document(_payload(response), "repository document", max_bytes=max_bytes)
        if document.path != path:
            raise GitHubError("GitHub returned a different file than requested.")
        return document

    def get_security_policy(self, snapshot: RepositorySnapshot) -> DocumentEvidence | None:
        for path in SECURITY_PATHS:
            if policy := self.get_file(snapshot, path):
                return policy
        self._confirm_revision(snapshot, "Security policy")
        return None

    def _confirm_revision(self, snapshot: RepositorySnapshot, evidence_name: str) -> None:
        endpoint = f"/repos/{snapshot.repository.full_name}/commits/{snapshot.commit_sha}"
        try:
            commit = _payload(self._get(endpoint))
        except GitHubError as error:
            raise GitHubError(f"{evidence_name} absence could not be confirmed. {error}") from None
        if commit.get("sha") != snapshot.commit_sha:
            raise GitHubError(f"{evidence_name} absence could not be confirmed at the assessed commit.")

    def _get(
        self, path: str, *, params: dict[str, str] | None = None, timeout_seconds: float = 10.0,
    ) -> httpx.Response:
        url = f"{API_ROOT}{path}"
        attempt = 0
        while True:
            timeout = request_seconds(timeout_seconds)
            if timeout == 0:
                raise GitHubError("The turn time budget expired before GitHub retrieval finished.")
            attempt += 1
            try:
                if isinstance(self._transport, httpx.AsyncClient):
                    assert self._runner is not None
                    return self._runner.run(self._async_get(url, params, timeout))
                return self._transport.get(url, params=params, follow_redirects=False, timeout=timeout)
            except (httpx.TimeoutException, TimeoutError):
                retry = attempt == 1 and request_seconds(timeout_seconds) > 0
                logger.info("github_read_timeout attempt=%d retry=%s", attempt, retry)
                if not retry:
                    raise GitHubError("GitHub did not respond in time. Try again.") from None
            except (httpx.RequestError, httpx.InvalidURL):
                raise GitHubError("Could not make a request to the GitHub API.") from None


    async def _async_get(self, url: str, params: dict[str, str] | None, timeout: float) -> httpx.Response:
        async with asyncio.timeout(timeout):
            return await self._transport.get(url, params=params, follow_redirects=False, timeout=timeout)


def _tree_sha(commit: dict[str, Any]) -> str | None:
    details = commit.get("commit")
    tree = details.get("tree") if isinstance(details, dict) else None
    sha = tree.get("sha") if isinstance(tree, dict) else None
    return sha if isinstance(sha, str) and COMMIT_SHA.fullmatch(sha) else None


def _payload(response: httpx.Response) -> dict[str, Any]:
    data = _response_data(response)
    if not isinstance(data, dict):
        raise GitHubError("GitHub returned an unexpected response.")
    return data


def _response_data(response: httpx.Response) -> Any:
    if response.status_code == 429 or (
        response.status_code == 403
        and ("retry-after" in response.headers or response.headers.get("x-ratelimit-remaining") == "0")
    ):
        raise GitHubRateLimit("GitHub's API rate limit was reached. Try again when the limit resets.")
    if response.status_code in {401, 403}:
        raise GitHubError("GitHub denied access. Check the repository URL or GitHub token.")
    if response.status_code == 404:
        raise GitHubError("The requested public repository or revision is unavailable.")
    if response.status_code == 409:
        raise GitHubError("The repository has no accessible commit to assess.")
    if response.status_code != 200:
        raise GitHubError(f"GitHub returned HTTP {response.status_code}.")
    try:
        return response.json()
    except ValueError:
        raise GitHubError("GitHub returned an unexpected response.") from None


def _document(payload: dict[str, Any], label: str, *, max_bytes: int = MAX_DOCUMENT_BYTES) -> DocumentEvidence:
    path = payload.get("path")
    if payload.get("type") != "file" or not isinstance(path, str) or not _is_file_path(path):
        raise GitHubError(f"GitHub did not return a readable {label} file.")
    size = payload.get("size")
    if type(size) is int and size > max_bytes:
        raise GitHubError(f"The {label} exceeds the evidence size limit.")

    content = payload.get("content")
    if payload.get("encoding") != "base64" or not isinstance(content, str):
        raise GitHubError(f"GitHub did not return a readable {label} file.")
    encoded = "".join(content.splitlines())
    if len(encoded) > 4 * ((max_bytes + 2) // 3):
        raise GitHubError(f"The {label} exceeds the evidence size limit.")
    try:
        data = base64.b64decode(encoded, validate=True)
        text = data.decode("utf-8-sig")
    except ValueError:
        raise GitHubError(f"GitHub returned a {label} that could not be decoded as text.") from None
    if len(data) > max_bytes:
        raise GitHubError(f"The {label} exceeds the evidence size limit.")
    if size is not None and (type(size) is not int or size != len(data)):
        raise GitHubError(f"GitHub returned an inconsistent {label} file size.")
    return DocumentEvidence(path, text)


def _is_file_path(path: str) -> bool:
    return (
        "\\" not in path
        and all(ord(character) >= 32 for character in path)
        and all(part not in {"", ".", ".."} for part in path.split("/"))
    )
