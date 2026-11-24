"""Render the validated assessment shown in the UI as Markdown."""

import re
from html import escape

from thndr_compliance.agent import AssessmentResult

MARKDOWN_PUNCTUATION = re.compile(r"([\\`*_{}\[\]()#+!|])")


def _plain(text: str) -> str:
    return MARKDOWN_PUNCTUATION.sub(r"\\\1", escape(text, quote=False))


def render_markdown(result: AssessmentResult) -> str:
    snapshot = result.snapshot
    repository = snapshot.repository.full_name
    revision = f"https://github.com/{repository}/tree/{snapshot.commit_sha}"
    lines = [
        "# Repository compliance assessment",
        "",
        f"- **Repository** [{repository}](https://github.com/{repository})",
        f"- **Default branch** {_plain(snapshot.default_branch)}",
        f"- **Assessed commit** [`{snapshot.commit_sha}`]({revision})",
        f"- **Assessed at** {result.assessed_at.isoformat(timespec='seconds')}",
    ]
    for title, criterion, finding in result.controls:
        lines.extend([
            "", f"## {title}", "", _plain(criterion), "",
            f"**Status** `{finding.status}`", "",
            _plain(" ".join(finding.explanation.split())),
        ])
        citations = [(item.source_url, item.quote) for item in finding.citations]
        if not citations and finding.source_url:
            citations.append((finding.source_url, finding.excerpt or ""))
        for number, (url, quote) in enumerate(citations, 1):
            lines.extend(["", f"[Open evidence {number}]({url})"])
            if quote:
                lines.extend(["", *(f"> {_plain(line)}" for line in quote.splitlines())])
        if finding.remediation:
            lines.extend(["", f"**Next step** {_plain(finding.remediation)}"])
    if result.coverage is not None:
        lines.extend(["", "## Evidence coverage", "",
                      "Applies to Model Documentation and AI Transparency on this assessment run."])
        sections = result.coverage.sections()
        if not sections:
            lines.extend(["", "No candidate documents were found."])
        for label, items in sections:
            lines.extend(["", f"**{label}**", "", *(f"- {_plain(item)}" for item in items)])
    return "\n".join(lines) + "\n"
