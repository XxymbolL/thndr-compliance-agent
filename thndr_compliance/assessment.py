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
    parse_repository_url,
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
REPORTING_LINK = re.compile(r"\b(?:at|to|via|through|using|use)\s+[^.;\n]{0,90}?https://[^\s<>]+", re.I)
PROHIBITION = re.compile(r"\b(?:do not|don['’]t|never|avoid|must not|should not)\b", re.I)
RETIRED_CHANNEL = re.compile(
    r"\b(?:discontinued|retired|formerly|previously|no longer (?:monitor\w*|accept\w*|available)|"
    r"(?:reporting|channel|form|mailbox)\b[^.!?;]{0,50}\b(?:closed|disabled|inactive|unavailable))\b", re.I,
)
PROSE_CLAUSE = re.compile(r"(?<=[.!?])\s+|;\s*")
SECTION_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+)")
LIMITATION_CLAUSE = re.compile(r"(?<=[.!?])\s+|[\n;]+|,?\s+\b(?:but|while|whereas)\s+", re.I)
ARTIFACT_SUBJECT = re.compile(
    r"\b(?:viewer|dashboard|score display|result formatting|leaderboard|benchmark interface|"
    r"(?:evaluation|training|test) (?:data(?:set)?|corpus))\b", re.I,
)
MODEL_SUBJECT = re.compile(r"\b(?:model(?:'s|s)?|predictions?|outputs?|generated (?:text|transcripts?))\b", re.I)
DENIED_DEFECT = re.compile(
    r"\b(?:no|not|never|without|didn['’]t|doesn['’]t|don['’]t|isn['’]t|aren['’]t)\b", re.I,
)
LIMITATION_SIGNAL = re.compile(
    r"\b(?:unreliab\w*|prone to|(?:do(?:es)? not|cannot|can't|unable to|doesn't) support|"
    r"recommend against|not (?:recommended|designed|suitable|intended) for|"
    r"(?:may|might|can|often|sometimes) (?:hallucinat\w*|fail|omit|miss|misrecognize|misclassify|repeat|struggle|"
    r"misinterpret|produce errors|generate incorrect|include (?:text|words))\w*|"
    r"truncat\w* (?:inputs?|audio|recordings?|sequences?)|"
    r"(?:uneven|lower|reduced|poor|inconsistent) (?:accuracy|performance|reliability|quality)|"
    r"(?P<metric>(?:accuracy|performance|precision|recall|reliability|quality|errors?|hallucinations?)\b[^.!?;]{0,60}?"
    r"\b(?:drop\w*|declin\w*|fall\w*|falls?|fell|decreas\w*|increas\w*|degrad\w*|"
    r"uneven|worse|lower|higher|worsen\w*|vary|varies|suffer\w*)))\b", re.I,
)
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
    review_note: str | None = None


def check_readme(
    github: GitHubClient, url: str
) -> tuple[RepositorySnapshot, Finding]:
    snapshot = github.resolve(parse_repository_url(url))
    return snapshot, _check(snapshot, github.get_readme, assess_readme)


def check_objective_controls(
    github: GitHubClient, snapshot: RepositorySnapshot, *,
    previous: tuple[tuple[str, str, Finding], ...] = (),
    get_readme: Callable[[], DocumentEvidence | None] | None = None,
) -> tuple[tuple[str, str, Finding], ...]:
    saved = {name: finding for name, _, finding in previous if not finding.retrieval_failed}
    def readme(revision: RepositorySnapshot) -> DocumentEvidence | None:
        return get_readme() if get_readme is not None else github.get_readme(revision)

    return (
        ("Documentation", DOCUMENTATION_CRITERION,
         saved.get("Documentation") or _check(snapshot, readme, assess_readme)),
        ("Licensing", LICENSING_CRITERION,
         saved.get("Licensing") or _check(snapshot, github.get_license, assess_license)),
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
        )
    if evidence.spdx_id in APPROVED_LICENSES:
        return Finding("PASS", f"GitHub identifies the repository license as {evidence.spdx_id}.", source)
    return Finding(
        "FAIL",
        f"GitHub identifies the license as {evidence.spdx_id}, outside the approved list.",
        source_url=source,
        remediation="Review the licensing requirement with the repository maintainer.",
    )


def is_model_limitation(quote: str) -> bool:
    for clause in LIMITATION_CLAUSE.split(quote):
        for signal in LIMITATION_SIGNAL.finditer(clause):
            subject = clause[:signal.start()]
            artifact = ARTIFACT_SUBJECT.search(subject)
            model = MODEL_SUBJECT.search(subject)
            if artifact and (model is None or artifact.start() < model.start()):
                continue
            if DENIED_DEFECT.search(" ".join(subject.split()[-4:])) or (
                signal["metric"] and DENIED_DEFECT.search(signal["metric"])
            ):
                continue
            return True
    return False


def _reporting_instruction(text: str, next_line: str) -> str | None:
    clauses = PROSE_CLAUSE.split(text)
    for index, clause in enumerate(clauses):
        if PROHIBITION.search(clause) or RETIRED_CHANNEL.search(clause):
            continue
        action = REPORTING_ACTION.search(clause)
        if not action:
            continue
        after_action = clause[action.end():]
        if not (REPORTING_CHANNEL.search(after_action) or REPORTING_LINK.search(after_action)):
            continue
        following = clauses[index + 1] if index + 1 < len(clauses) else next_line
        if not RETIRED_CHANNEL.search(following):
            return clause
    return None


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
    reporting_heading = None
    fence = ""
    for number, line in enumerate(lines, start=1):
        text = line.strip()
        marker = text[:3]
        if marker in ("```", "~~~") and (not fence or marker == fence):
            fence = "" if fence else marker
            continue
        if fence:
            continue
        heading = SECTION_HEADING.match(line)
        if heading:
            title = heading[1]
            reporting_heading = number if SECURITY_CONTEXT.search(title) and not PROHIBITION.search(title) else None
            continue
        next_line = lines[number].strip() if number < len(lines) else ""
        if (instruction := _reporting_instruction(text, next_line)) is None:
            continue
        explicit_context = SECURITY_CONTEXT.search(instruction)
        if not explicit_context and reporting_heading is None:
            continue
        start = number if explicit_context else reporting_heading
        source = snapshot.file_url(evidence.path, line=start)
        excerpt = text[:200]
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
    )
