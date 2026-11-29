"""Render the validated assessment shown in the UI as Markdown."""

import re
from html import escape

from thndr_compliance.assessment import AssessmentResult, Citation, Finding
from thndr_compliance.evidence import ReviewCoverage

MARKDOWN_PUNCTUATION = re.compile(r"([\\`*_{}\[\]()#+!|])")
REPORT_TITLE = "Repository compliance assessment"
CITATION_LABELS = {"model_card": "Model card", "intended_use": "Intended use", "limitation": "Limitation"}
COVERAGE_DESCRIPTION = "Evidence reviewed at the assessed commit."
SCOPE_AND_METHOD = (
    "The Thndr repository rubric evaluates five controls against public evidence at the assessed commit. "
    "Security checks the first existing SECURITY.md at the supported paths for non-whitespace text.",
    "Python checks Documentation, Licensing, and Security using evidence from GitHub REST. The agent reviews "
    "the pinned license text when GitHub cannot identify it. For Model Documentation and AI Transparency, "
    "the agent selects likely evidence from the pinned file tree. Python checks the cited passages and "
    "records which files were reviewed.",
)
STATUS_DEFINITIONS = {
    "PASS": "the evidence supports the criterion.",
    "FAIL": "the completed review found missing or insufficient evidence.",
    "UNKNOWN": "a necessary document read or API failure prevented a decision.",
}


def status_counts(result: AssessmentResult) -> dict[str, int]:
    return {status: sum(control.finding.status == status for control in result.controls)
            for status in STATUS_DEFINITIONS}


def summary_action(finding: Finding) -> str:
    return finding.remediation if finding.status != "PASS" and finding.remediation else ""


def report_citations(finding: Finding) -> tuple[Citation, ...]:
    if finding.citations:
        return finding.citations
    if finding.source_url:
        return (Citation(finding.source_url, finding.excerpt or ""),)
    return ()


def citation_label(citation: Citation, number: int) -> str:
    return CITATION_LABELS.get(citation.kind, f"Open evidence {number}")


def coverage_entries(result: AssessmentResult) -> tuple[tuple[str, ReviewCoverage], ...]:
    return tuple((control.name, control.finding.coverage) for control in result.controls
                 if control.finding.coverage is not None)


def _plain(text: str) -> str:
    return MARKDOWN_PUNCTUATION.sub(r"\\\1", escape(text, quote=False))


def render_markdown(result: AssessmentResult) -> str:
    snapshot = result.snapshot
    repository = snapshot.repository.full_name
    revision = f"https://github.com/{repository}/tree/{snapshot.commit_sha}"
    lines = [
        f"# {REPORT_TITLE}",
        "",
        f"- **Repository** [{repository}](https://github.com/{repository})",
        f"- **Default branch** {_plain(snapshot.default_branch)}",
        f"- **Assessed commit** [`{snapshot.commit_sha}`]({revision})",
        f"- **Assessed at** {result.assessed_at.isoformat(timespec='seconds')}",
        "", "## Summary", "",
        " · ".join(f"{count} {status}" for status, count in status_counts(result).items()),
        "", "| Control | Status | Next action |", "| --- | --- | --- |",
    ]
    for control in result.controls:
        finding = control.finding
        action = _plain(" ".join(summary_action(finding).split()))
        lines.append(f"| {_plain(control.name)} | `{finding.status}` | {action} |")
    lines.extend(["", "## Scope and methodology"])
    for paragraph in SCOPE_AND_METHOD:
        lines.extend(["", paragraph])
    lines.append("")
    lines.extend(f"- `{status}` means {definition}" for status, definition in STATUS_DEFINITIONS.items())

    for control in result.controls:
        finding = control.finding
        lines.extend([
            "", f"## {control.name}", "", _plain(control.criterion), "",
            f"**Status** `{finding.status}`", "",
            _plain(" ".join(finding.explanation.split())),
        ])
        if finding.missing_paths:
            lines.extend(["", "**Paths checked at the assessed commit**", ""])
            lines.extend(f"- `{path}` — Not found" for path in finding.missing_paths)
        for number, citation in enumerate(report_citations(finding), 1):
            lines.extend(["", f"[{citation_label(citation, number)}]({citation.source_url})"])
            if citation.quote:
                lines.append("")
                lines.extend(f"> {_plain(line)}" if line.strip() else ">" for line in citation.quote.splitlines())
        if finding.remediation:
            lines.extend(["", f"**Next step** {_plain(finding.remediation)}"])
        if finding.retest:
            lines.extend(["", f"**Retest** {_plain(finding.retest)}"])
    if entries := coverage_entries(result):
        lines.extend(["", "## Evidence coverage", "", COVERAGE_DESCRIPTION])
        for name, coverage in entries:
            lines.extend(["", f"### {_plain(name)}"])
            sections = coverage.sections()
            if not sections:
                lines.extend(["", "No candidate documents were found."])
            for label, items in sections:
                lines.extend(["", f"**{label}**", "", *(f"- {_plain(item)}" for item in items)])
    return "\n".join(lines) + "\n"
