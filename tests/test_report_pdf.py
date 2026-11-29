from datetime import datetime, timezone
from io import BytesIO

from pypdf import PdfReader

from thndr_compliance.assessment import AssessmentResult, Citation, ControlResult, Finding, assess_security
from thndr_compliance.evidence import ReviewCoverage
from thndr_compliance.github import SECURITY_PATHS, Repository, RepositorySnapshot
from thndr_compliance.report import render_markdown
from thndr_compliance.report_pdf import render_pdf


def test_pdf_preserves_findings_remediation_and_pinned_links():
    snapshot = RepositorySnapshot(Repository("example", "research"), "main", "a" * 40)
    long_path = "docs/" + "long-segment-" * 14 + "guide.md"
    use = Citation(snapshot.file_url(long_path, line=5), "<note>Transcribe café recordings.</note>", "intended_use")
    long_quote = "A very long source observation. " + "uninterrupted" * 45 + " end of excerpt."
    limitation = Citation(snapshot.file_url("model-card.md", line=12), long_quote, "limitation")
    coverage = ReviewCoverage(
        reviewed=("README.md", long_path),
        partial=("model-card.md",),
        unreviewed=tuple(f"docs/subdirectory/candidate-{number:03d}.md" for number in range(115)),
        unavailable=(("docs/restricted.md", "GitHub API rate limit reached."),),
        issues=("The inventory was truncated.",),
        outside_scope=("examples/demo.ipynb",),
    )
    assessment = AssessmentResult(
        snapshot,
        (
            ControlResult("Documentation", "Nonempty README", Finding("PASS", "The README is readable.",
                source_url=snapshot.file_url("README.md", line=1), excerpt="# Example")),
            ControlResult("Licensing", "Approved license", Finding("PASS", "GitHub identifies MIT.",
                source_url=snapshot.file_url("LICENSE"))),
            ControlResult("Model Documentation", "Model card", Finding("UNKNOWN", "Could not read docs/restricted.md.",
                remediation="Retry at this commit.", coverage=coverage)),
            ControlResult("AI Transparency", "Intended use and limitations", Finding("PASS", "Both are documented.",
                citations=(use, limitation), coverage=ReviewCoverage(("model-card.md",), (), (), (), ()))),
            ControlResult("Security", "In-repo policy", assess_security(snapshot, None)),
        ),
        (),
        assessed_at=datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc),
    )
    markdown = render_markdown(assessment)
    reader = PdfReader(BytesIO(render_pdf(assessment)))
    content = " ".join(" ".join(page.extract_text().split()) for page in reader.pages)
    assert all(f"{count} {status}" in content for count, status in [(3, "PASS"), (1, "FAIL"), (1, "UNKNOWN")])
    assert snapshot.commit_sha in content and snapshot.commit_sha in markdown
    assert "2026-01-02T03:04:00+00:00" in content
    for name, criterion, finding in assessment.controls:
        assert name in content and criterion in content and finding.explanation in content
        if finding.remediation:
            assert finding.remediation in content
    assert "<note>Transcribe café recordings.</note>" in content
    assert "end of excerpt." in content
    assert all(f"{path} - Not found" in content for path in SECURITY_PATHS)
    assert "docs/subdirectory/candidate-114.md" in content
    assert "GitHub API rate limit reached." in content
    for report in (content, markdown):
        assert "Outside document review scope" in report
        assert "examples/demo.ipynb" in report
        scope_report = report.split("Evidence coverage", 1)[1]
        assert "Model Documentation" in scope_report and "AI Transparency" in scope_report
        assert scope_report.index("docs/restricted.md") < scope_report.index("AI Transparency")

    links = set()
    for page in reader.pages:
        for entry in page.get("/Annots", []):
            destination = entry.get_object().get("/A")
            if destination and "/URI" in destination:
                links.add(destination["/URI"])
    expected = {use.source_url, limitation.source_url, snapshot.file_url("README.md", line=1),
                snapshot.file_url("LICENSE"), f"https://github.com/{snapshot.repository.full_name}",
                f"https://github.com/{snapshot.repository.full_name}/tree/{snapshot.commit_sha}"}
    assert links == expected
    assert all(link in markdown for link in expected)
