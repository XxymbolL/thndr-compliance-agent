"""Score the configured model on fixed agent decisions and pinned evidence."""

import base64
import json
import re
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import httpx

from thndr_compliance.agent import AssessmentResult, EvidenceTools, run_assessment
from thndr_compliance.assessment import Citation
from thndr_compliance.chat import ask
from thndr_compliance.github import GitHubClient, Repository, RepositorySnapshot
from thndr_compliance.llm import (
    DEFAULT_ASSESSMENT_TIMEOUT_SECONDS, GatewayError, Message, ModelClient, ModelReply, Tool, model_client_from_env,
)

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/agent.json"
COMMIT = "a" * 40
TREE = "b" * 40
OBJECTIVE = {
    "Documentation": {"status": "PASS", "sources": ["README.md#L1"]},
    "Licensing": {"status": "PASS", "sources": ["LICENSE"]},
    "Security": {"status": "FAIL"},
}


class _ObservedModel:
    """Record adapter errors even when the agent returns a fallback finding."""

    def __init__(self, client: ModelClient):
        self.client = client
        self.model = client.model
        self.assessment_timeout_seconds = getattr(client, "assessment_timeout_seconds",
                                                  DEFAULT_ASSESSMENT_TIMEOUT_SECONDS)
        self.error: GatewayError | None = None

    def complete(self, messages: Sequence[Message], *, tools: Sequence[Tool] = (),
                 required_tool: str | None = None) -> ModelReply:
        try:
            return self.client.complete(messages, tools=tools, required_tool=required_tool)
        except GatewayError as error:
            self.error = error
            raise


def _fixture_response(repository: Repository, documents: dict[str, str], blocked_path: str | None,
                      request: httpx.Request) -> httpx.Response:
    endpoint = f"/repos/{repository.full_name}"
    assert request.url.host == "api.github.com"
    assert request.url.path == endpoint or request.url.path.startswith(f"{endpoint}/")
    path = request.url.path.removeprefix(endpoint)
    if not path:
        return httpx.Response(200, json={"full_name": repository.full_name, "default_branch": "main", "private": False})
    if path in {"/commits/main", f"/commits/{COMMIT}"}:
        return httpx.Response(200, json={"sha": COMMIT, "commit": {"tree": {"sha": TREE}}})
    if path == f"/git/trees/{TREE}":
        assert request.url.params.get("recursive") == "1"
        return httpx.Response(200, json={"sha": TREE, "truncated": False, "tree": [
            {"path": name, "type": "blob", "mode": "100644"} for name in documents
        ]})
    assert request.url.params.get("ref") == COMMIT
    if path == "/license":
        return httpx.Response(200, json={"type": "file", "path": "LICENSE", "license": {"spdx_id": "MIT"}})
    assert path == "/readme" or path.startswith("/contents/")
    file_path = "README.md" if path == "/readme" else path.removeprefix("/contents/")
    if file_path == blocked_path:
        return httpx.Response(429)
    if file_path not in documents:
        return httpx.Response(404)
    return httpx.Response(200, json={"type": "file", "path": file_path, "encoding": "base64",
                                     "content": base64.b64encode(documents[file_path].encode()).decode()})


def _citation_status(snapshot: RepositorySnapshot, documents: dict[str, str], citations: Sequence[Citation],
                     labels: Sequence[str]) -> str:
    if not citations:
        return "missing labeled evidence" if labels else "none"
    paths = {snapshot.file_url(path): path for path in documents}
    supported = set()
    for citation in citations:
        url, separator, anchor = citation.source_url.partition("#")
        path = paths.get(url)
        if path is None:
            return "invalid permalink or quote"
        supported.add(path)
        if path == "LICENSE" and not separator and not citation.quote:
            continue
        match = re.fullmatch(r"L([1-9][0-9]*)(?:-L([1-9][0-9]*))?", anchor)
        if not match or not citation.quote.strip():
            return "invalid permalink or quote"
        start, end = int(match[1]), int(match[2] or match[1])
        lines = documents[path].split("\n")
        if (not 1 <= start <= end <= len(lines) or end - start != citation.quote.count("\n")
                or citation.quote not in "\n".join(lines[start - 1:end])):
            return "invalid permalink or quote"
        supported.update(f"{path}#L{line}" for line, text in enumerate(citation.quote.split("\n"), start)
                         if text.strip())
    return "valid" if set(labels) <= supported else "missing labeled evidence"


def _report_check(label: str, expected: str, actual: str, citations: str,
                  *, context: str = "", context_ok: bool = True) -> bool:
    passed = expected == actual and citations in {"valid", "none"} and context_ok
    verdict = "OK" if passed else "MISMATCH"
    print(f"  {verdict} {label} | expected {expected}, got {actual} | citations: {citations}{context}")
    return passed


def _score_assessment(case, snapshot: RepositorySnapshot, documents: dict[str, str], result: AssessmentResult) -> bool:
    if result.snapshot != snapshot:
        print("  MISMATCH Assessment snapshot differs from the fixture commit.")
        return False
    blocked = case.get("blocked_path")
    readable = {path: text for path, text in documents.items() if path != blocked}
    findings = {name: finding for name, _, finding in result.controls}
    expectations = OBJECTIVE | case["expected"]
    if findings.keys() != expectations.keys():
        print("  MISMATCH Assessment returned a different set of controls.")
        return False
    checks = []
    for name, finding in findings.items():
        expected = expectations[name]
        evidence = finding.citations
        if not evidence and finding.source_url:
            evidence = (Citation(finding.source_url, finding.excerpt or ""),)
        citations = _citation_status(snapshot, readable, evidence, expected.get("sources", ()))
        context, context_ok = "", True
        if name in case["expected"] and expected["status"] == "FAIL":
            context_ok = result.coverage is not None and result.coverage.complete
            context = " | coverage: complete" if context_ok else " | coverage: incomplete"
        if expected["status"] == "UNKNOWN" and blocked:
            unavailable = dict(result.coverage.unavailable) if result.coverage is not None else {}
            context_ok = blocked in unavailable and blocked in finding.explanation and "rate limit" in finding.explanation
            context = " | coverage: blocked file recorded" if context_ok else " | coverage: blocked file missing"
        if finding.status == "UNKNOWN":
            context += f" | reason: {' '.join(finding.explanation.split())}"
        if finding.review_note:
            context += f" | agent review: {' '.join(finding.review_note.split())}"
        checks.append(_report_check(name, expected["status"], finding.status, citations,
                                    context=context, context_ok=context_ok))
    return all(checks)


def _evaluate_case(case, repository_case, model: ModelClient) -> bool:
    repository = Repository("example", repository_case["name"])
    documents = {**repository_case["documents"], "LICENSE": "MIT License"}
    respond = partial(_fixture_response, repository, documents, repository_case.get("blocked_path"))
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        github = GitHubClient(transport)
        snapshot = github.resolve(repository)
        if "question" not in case:
            return _score_assessment(case, snapshot, documents, run_assessment(github, snapshot, model))

        answer = ask(model, EvidenceTools(github, snapshot), case["question"])
        expected = case["expected"]
        citations = _citation_status(snapshot, documents, answer.citations, expected.get("sources", ()))
        expected_fact = expected.get("answer_contains")
        fact_ok = expected_fact is None or expected_fact.casefold() in answer.text.casefold()
        context = "" if fact_ok else " | answer: missing expected fact"
        return _report_check("Chat", expected["status"], answer.status, citations, context=context, context_ok=fact_ok)


def main() -> int:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    repositories = {case["name"]: case for case in fixture["assessments"]}
    cases = [*fixture["assessments"], *fixture["chats"]]
    passed = mismatched = blocked = skipped = 0
    try:
        with model_client_from_env() as client:
            model = _ObservedModel(client)
            print(f"Model: {model.model}", flush=True)
            for case in cases:
                if model.error is not None:
                    print(f"SKIP {case['name']} | gateway error")
                    skipped += 1
                    continue
                print(case["name"], flush=True)
                repository_case = repositories[case.get("repository", case["name"])]
                matched = _evaluate_case(case, repository_case, model)
                if model.error is not None:
                    print(f"Gateway error: {model.error}", file=sys.stderr)
                    blocked += 1
                elif matched:
                    passed += 1
                else:
                    mismatched += 1
    except GatewayError as error:
        print(f"Gateway error: {error}", file=sys.stderr)
        skipped = len(cases) - passed - mismatched - blocked

    print(f"\nCases: {passed} passed | {mismatched} mismatched | {blocked} gateway-blocked | {skipped} skipped")
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
