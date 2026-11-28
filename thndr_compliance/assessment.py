"""Deterministic evaluation of repository evidence."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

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
SECURITY_CRITERION = "The repository contains a security reporting policy."
APPROVED_LICENSES = {"MIT", "Apache-2.0"}
REPORTING_ACTION = re.compile(r"\b(?:report(?:ed)?|submit(?:ted)?|disclose|contact|e-?mail|send|file)\b", re.I)
SECURITY_CONTEXT = re.compile(r"\b(?:vulnerabilit\w*|security (?:issue|advisory|advisories|bug|team)|disclosure)\b", re.I)
REPORTING_CHANNEL = re.compile(
    r"\bGitHub(?:['’]s)? (?:Security Advisor(?:y|ies)|private vulnerability reporting)\b"
    r"|[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.I,
)
REPORTING_LINK = re.compile(r"\b(?:at|to|via|through|using|use)\s+[^.;\n]{0,90}?(https://[^\s<>]+)", re.I)
SUBMISSION_DESTINATION = re.compile(
    r"\b(?:form|portal|intake|hackerone|bugcrowd)\b|/(?:reports?|submit|security/advisories/new)(?:[/?#)\]>]|$)", re.I,
)
PROHIBITION = re.compile(r"\b(?:do not|don['’]t|never|avoid|must not|should not)\b", re.I)
RETIRED_CHANNEL = re.compile(
    r"\b(?:discontinued|retired|formerly|previously|no longer (?:monitor\w*|accept\w*|available|active|used)|"
    r"(?:reporting|channel|form|mailbox)\b[^.!?;]{0,50}\b(?:closed|disabled|inactive|unavailable|paused|suspended)|"
    r"(?:not (?:currently )?(?:being )?(?:accepted|accepting)|do not accept|aren['’]t (?:being )?accepted)"
    r")\b", re.I,
)
PUBLIC_REPORTS = re.compile(r"\bpublic (?:reports?|issues?|disclosures?|posts?)\b|\breport\w* publicly\b", re.I)
EMAIL_ROUTE = re.compile(r"\b(?:e-?mail|mailbox|address)\b", re.I)
FORM_ROUTE = re.compile(r"\b(?:form|portal|intake)\b", re.I)
REPORTING_URL = re.compile(r"https://[^\s<>]+", re.I)
PROSE_CLAUSE = re.compile(r"(?<=[.!?])\s+|;\s*")
SECTION_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+)")
Evidence = TypeVar("Evidence")


@dataclass(frozen=True)
class Citation:
    source_url: str
    quote: str
    kind: str | None = None


@dataclass(frozen=True)
class Finding:
    status: Literal["PASS", "FAIL", "UNKNOWN"]
    explanation: str
    source_url: str | None = None
    excerpt: str | None = None
    remediation: str | None = None
    citations: tuple[Citation, ...] = ()
    retrieval_failed: bool = False
    missing_paths: tuple[str, ...] = ()
    retest: str | None = None
    reason: str | None = None


def check_objective_controls(
    github: GitHubClient, snapshot: RepositorySnapshot, *,
    previous: tuple[tuple[str, str, Finding], ...] = (),
    get_readme: Callable[[], DocumentEvidence | None] | None = None,
    get_license: Callable[[RepositorySnapshot], LicenseEvidence | None] | None = None,
) -> tuple[tuple[str, str, Finding], ...]:
    saved = {name: finding for name, _, finding in previous if not finding.retrieval_failed}
    def readme(revision: RepositorySnapshot) -> DocumentEvidence | None:
        return get_readme() if get_readme is not None else github.get_readme(revision)

    return (
        ("Documentation", DOCUMENTATION_CRITERION,
         saved.get("Documentation") or _check(snapshot, readme, assess_readme)),
        ("Licensing", LICENSING_CRITERION,
         saved.get("Licensing") or _check(snapshot, get_license or github.get_license, assess_license)),
        ("Security", SECURITY_CRITERION,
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
    source = snapshot.file_url(evidence.path)
    if not evidence.spdx_id or evidence.spdx_id in {"NONE", "NOASSERTION", "Other"}:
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


def _reporting_destination(clause: str) -> tuple[str, str] | None:
    action = REPORTING_ACTION.search(clause)
    if not action or PROHIBITION.search(clause):
        return None
    after_action = clause[action.end():]
    if channel := REPORTING_CHANNEL.search(after_action):
        name = channel[0].casefold()
        return ("email" if "@" in name else "github"), name
    link = REPORTING_LINK.search(after_action)
    if link and SUBMISSION_DESTINATION.search(link[0]):
        return "form", link[1].rstrip(")]>.,").casefold()
    return None


def _close_reporting_route(
    clause: str, routes: dict[tuple[str, str], tuple[int, int, str]],
    closed_in_section: set[str], explicitly_closed: set[str],
) -> None:
    if PUBLIC_REPORTS.search(clause):
        return
    destinations = {
        value.rstrip(")]>.,").casefold()
        for value in (*REPORTING_CHANNEL.findall(clause), *REPORTING_URL.findall(clause))
    }
    if destinations:
        explicitly_closed.update(destinations)
        for route in list(routes):
            if route[1] in destinations:
                del routes[route]
        return
    kind = "email" if EMAIL_ROUTE.search(clause) else "form" if FORM_ROUTE.search(clause) else None
    if kind:
        # A reference such as "this mailbox" qualifies the most recent route of that kind.
        if route := next((route for route in reversed(routes) if route[0] == kind), None):
            del routes[route]
            closed_in_section.add(route[1])
    else:
        routes.clear()


def assess_security(snapshot: RepositorySnapshot, evidence: DocumentEvidence | None) -> Finding:
    if evidence is None:
        return Finding(
            "FAIL",
            "The repository checks confirmed that a security reporting policy was absent at the assessed commit.",
            remediation="Add SECURITY.md with instructions for reporting vulnerabilities.",
            missing_paths=SECURITY_PATHS,
            retest="Re-run the assessment at the commit that adds the policy.",
        )
    lines = evidence.text.split("\n")
    routes: dict[tuple[str, str], tuple[int, int, str]] = {}
    completed: list[tuple[tuple[str, str], tuple[int, int, str]]] = []
    closed_in_section: set[str] = set()
    explicitly_closed: set[str] = set()
    reporting_heading = None
    fence = ""
    for number, line in enumerate(lines, 1):
        text = line.strip()
        marker = text[:3]
        if marker in ("```", "~~~") and (not fence or marker == fence):
            fence = "" if fence else marker
            continue
        if fence:
            continue
        if heading := SECTION_HEADING.match(line):
            completed.extend(routes.items())
            routes.clear()
            closed_in_section.clear()
            title = heading[1]
            reporting_heading = number if SECURITY_CONTEXT.search(title) and not PROHIBITION.search(title) else None
            continue
        for clause in PROSE_CLAUSE.split(text):
            if RETIRED_CHANNEL.search(clause):
                _close_reporting_route(clause, routes, closed_in_section, explicitly_closed)
                continue
            route = _reporting_destination(clause)
            if not route or route[1] in closed_in_section or route[1] in explicitly_closed:
                continue
            start = number if SECURITY_CONTEXT.search(clause) else reporting_heading
            if start is not None:
                routes[route] = (start, number, clause)

    completed.extend(routes.items())
    for (_, destination), (start, number, instruction) in completed:
        if destination in explicitly_closed:
            continue
        source = snapshot.file_url(evidence.path, line=start)
        excerpt = instruction[:200]
        citations = ()
        if start != number:
            source += f"-L{number}"
            passage = "\n".join(lines[start - 1:number])
            if len(passage) <= 800:
                excerpt = passage
            else:
                citations = (
                    Citation(snapshot.file_url(evidence.path, line=start), lines[start - 1].strip()[:200]),
                    Citation(snapshot.file_url(evidence.path, line=number), excerpt),
                )
        return Finding("PASS", "The repository security policy includes vulnerability reporting information.",
                       source_url=source, excerpt=excerpt, citations=citations)
    source = snapshot.file_url(evidence.path)
    if not evidence.text.strip():
        return Finding(
            "FAIL",
            f"The priority security policy at {evidence.path} is empty. The check uses the first "
            f"existing path in this order: {', '.join(SECURITY_PATHS)}.",
            source_url=source,
            remediation="Add instructions for reporting security vulnerabilities.",
        )
    return Finding(
        "UNKNOWN",
        "A security policy file exists, but its reporting instructions could not be verified.",
        source_url=source,
        remediation="Review the policy for an actionable vulnerability reporting process.",
        reason="reporting_route",
    )
