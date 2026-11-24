"""Deterministic evaluation of repository evidence."""

from dataclasses import dataclass
from typing import Literal

from thndr_compliance.github import (
    GitHubClient,
    GitHubError,
    ReadmeEvidence,
    RepositorySnapshot,
    parse_repository_url,
)

DOCUMENTATION_CRITERION = "The repository contains a README with non-whitespace text."


@dataclass(frozen=True)
class DocumentationFinding:
    status: Literal["PASS", "FAIL", "UNKNOWN"]
    explanation: str
    source_url: str | None = None
    excerpt: str | None = None
    remediation: str | None = None


def check_readme(
    github: GitHubClient, url: str
) -> tuple[RepositorySnapshot, DocumentationFinding]:
    snapshot = github.resolve(parse_repository_url(url))
    try:
        evidence = github.get_readme(snapshot)
    except GitHubError as error:
        return snapshot, DocumentationFinding(
            "UNKNOWN",
            str(error),
            remediation="Resolve the evidence retrieval issue and run the check again.",
        )
    return snapshot, assess_readme(snapshot, evidence)


def assess_readme(
    snapshot: RepositorySnapshot, evidence: ReadmeEvidence | None
) -> DocumentationFinding:
    if evidence is None:
        return DocumentationFinding(
            "FAIL",
            "No repository README was found at the assessed commit.",
            remediation="Add a repository README that describes the project.",
        )

    for number, line in enumerate(evidence.text.split("\n"), start=1):
        excerpt = line.strip()
        if excerpt:
            return DocumentationFinding(
                "PASS",
                "The README at the assessed commit contains non-whitespace text.",
                source_url=snapshot.file_url(evidence.path, line=number),
                excerpt=excerpt[:200],
            )
    return DocumentationFinding(
        "FAIL",
        "The README at the assessed commit is empty or contains only whitespace.",
        source_url=snapshot.file_url(evidence.path),
        remediation="Add a description of the project to the README.",
    )
