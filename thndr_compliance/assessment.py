"""Assessment results and deterministic repository controls."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, NamedTuple, TypeVar

from thndr_compliance.evidence import ActivityEvent, ReviewCoverage
from thndr_compliance.github import (
    DocumentEvidence,
    GitHubClient,
    GitHubError,
    LicenseEvidence,
    RepositorySnapshot,
    SECURITY_PATHS,
)

DOCUMENTATION_CRITERION = "The repository contains a README with non-whitespace text."
LICENSING_CRITERION = "The repository uses MIT or Apache 2.0."
SECURITY_CRITERION = "A SECURITY.md file at a supported path contains non-whitespace text."
APPROVED_LICENSES = {"MIT", "Apache-2.0"}
Evidence = TypeVar("Evidence")
FindingStatus = Literal["PASS", "FAIL", "UNKNOWN"]
CitationKind = Literal["model_card", "intended_use", "limitation"]


@dataclass(frozen=True)
class Citation:
    source_url: str
    quote: str
    kind: CitationKind | None = None


@dataclass(frozen=True)
class Finding:
    status: FindingStatus
    explanation: str
    source_url: str | None = None
    excerpt: str | None = None
    remediation: str | None = None
    citations: tuple[Citation, ...] = ()
    retrieval_failed: bool = False
    missing_paths: tuple[str, ...] = ()
    retest: str | None = None
    reason: str | None = None
    coverage: ReviewCoverage | None = None


class ControlResult(NamedTuple):
    name: str
    criterion: str
    finding: Finding


@dataclass(frozen=True)
class AssessmentResult:
    snapshot: RepositorySnapshot
    controls: tuple[ControlResult, ...]
    activity: tuple[ActivityEvent, ...]
    assessed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def check_objective_controls(
    github: GitHubClient, snapshot: RepositorySnapshot, *,
    previous: tuple[ControlResult, ...] = (),
    get_readme: Callable[[], DocumentEvidence | None] | None = None,
    get_license: Callable[[RepositorySnapshot], LicenseEvidence | None] | None = None,
) -> tuple[ControlResult, ...]:
    saved = {control.name: control.finding for control in previous if not control.finding.retrieval_failed}
    def readme(revision: RepositorySnapshot) -> DocumentEvidence | None:
        return get_readme() if get_readme is not None else github.get_readme(revision)

    return (
        ControlResult("Documentation", DOCUMENTATION_CRITERION,
         saved.get("Documentation") or _check(snapshot, readme, assess_readme)),
        ControlResult("Licensing", LICENSING_CRITERION,
         saved.get("Licensing") or _check(snapshot, get_license or github.get_license, assess_license)),
        ControlResult("Security", SECURITY_CRITERION,
         saved.get("Security") or _check(snapshot, github.get_security_policy, assess_security)),
    )


def _check(
    snapshot: RepositorySnapshot,
    retrieve: Callable[[RepositorySnapshot], Evidence | None],
    assess: Callable[[RepositorySnapshot, Evidence | None], Finding],
) -> Finding:
    try:
        evidence = retrieve(snapshot)
    except GitHubError as error:
        return Finding(
            "UNKNOWN",
            str(error),
            remediation="Resolve the evidence retrieval issue and retry at this commit.",
            retrieval_failed=True,
            reason="retrieval",
        )
    return assess(snapshot, evidence)


def assess_readme(
    snapshot: RepositorySnapshot, evidence: DocumentEvidence | None
) -> Finding:
    if evidence is None:
        return Finding(
            "FAIL",
            "No repository README was found at the assessed commit.",
            remediation="Add a repository README that describes the project.",
        )

    for number, line in enumerate(evidence.text.split("\n"), start=1):
        excerpt = line.strip()
        if excerpt:
            return Finding(
                "PASS",
                "The README at the assessed commit contains non-whitespace text.",
                source_url=snapshot.file_url(evidence.path, line=number),
                excerpt=excerpt[:200],
            )
    return Finding(
        "FAIL",
        "The README at the assessed commit is empty or contains only whitespace.",
        source_url=snapshot.file_url(evidence.path),
        remediation="Add a description of the project to the README.",
    )


def assess_license(snapshot: RepositorySnapshot, evidence: LicenseEvidence | None) -> Finding:
    if evidence is None:
        return Finding(
            "FAIL",
            "GitHub detected no license and no conventional license file was found in the repository root.",
            remediation="Add an approved repository license if authorized to do so.",
        )
    if evidence.path is None:
        return Finding(
            "FAIL", f"Multiple license candidates exist at the repository root ({', '.join(evidence.candidates)}), "
                    "and no approved governing license could be established.",
            source_url=f"https://github.com/{snapshot.repository.full_name}/tree/{snapshot.commit_sha}",
            remediation="Clarify which license applies to the repository and assess that revision.",
            reason="license_conflict",
        )
    source = snapshot.file_url(evidence.path)
    if evidence.read_error:
        return Finding(
            "UNKNOWN", f"Could not read {evidence.path}. {evidence.read_error}", source_url=source,
            remediation="Retry at this commit to retrieve the license text.", retrieval_failed=True, reason="retrieval",
        )
    if not evidence.identified:
        return Finding(
            "UNKNOWN",
            "A license candidate exists, but GitHub did not identify its SPDX license.",
            source_url=source,
            remediation="Verify the license text and identify which license applies to the repository.",
            reason="license_identity",
        )
    if evidence.spdx_id in APPROVED_LICENSES:
        return Finding("PASS", f"GitHub identifies the repository license as {evidence.spdx_id}.", source)
    return Finding(
        "FAIL",
        f"GitHub identifies the license as {evidence.spdx_id}, outside the approved list.",
        source_url=source,
        remediation="Review the licensing requirement with the repository maintainer.",
    )


def assess_security(snapshot: RepositorySnapshot, evidence: DocumentEvidence | None) -> Finding:
    if evidence is None:
        return Finding(
            "FAIL",
            "No SECURITY.md file was found at the supported paths for this commit.",
            remediation="Add SECURITY.md with instructions for reporting vulnerabilities.",
            missing_paths=SECURITY_PATHS,
            retest="Re-run the assessment at the commit that adds the policy.",
        )
    for number, line in enumerate(evidence.text.split("\n"), start=1):
        if line.strip():
            return Finding(
                "PASS", f"Found a nonempty {evidence.path} at the assessed commit.",
                source_url=snapshot.file_url(evidence.path, line=number), excerpt=line.strip()[:200],
            )
    return Finding(
        "FAIL", f"The file at {evidence.path} is empty or contains only whitespace.",
        source_url=snapshot.file_url(evidence.path),
        remediation="Add instructions for reporting security vulnerabilities.",
    )
