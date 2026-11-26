from datetime import datetime, timezone
from io import BytesIO

from pypdf import PdfReader

from thndr_compliance.agent import AssessmentResult
from thndr_compliance.assessment import Citation, Finding, assess_security
from thndr_compliance.evidence import ReviewCoverage
from thndr_compliance.github import SECURITY_PATHS, Repository, RepositorySnapshot
from thndr_compliance.report import render_markdown
from thndr_compliance.report_pdf import render_pdf


def test_pdf_preserves_the_report_snapshot_and_links_across_pages():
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
    )
    assessment = AssessmentResult(
        snapshot,
        (
            ("Documentation", "Nonempty README", Finding("PASS", "The README is readable.",
                source_url=snapshot.file_url("README.md", line=1), excerpt="# Example")),
            ("Licensing", "Approved license", Finding("PASS", "GitHub identifies MIT.",
                source_url=snapshot.file_url("LICENSE"))),
            ("Model Documentation", "Model card", Finding("UNKNOWN", "Could not read docs/restricted.md.",
                remediation="Retry at this commit.")),
            ("AI Transparency", "Intended use and limitations", Finding("PASS", "Both are documented.",
                citations=(use, limitation))),
            ("Security", "In-repo policy", assess_security(snapshot, None)),
        ),
        (),
        assessed_at=datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc),
        coverage=coverage,
    )
    markdown = render_markdown(assessment)
    reader = PdfReader(BytesIO(render_pdf(assessment)))
    first = reader.pages[0].extract_text()
    content = " ".join(" ".join(page.extract_text().split()) for page in reader.pages)
    assert len(reader.pages) >= 3
    assert "Summary" in first
    assert "3 PASS" in first and "1 FAIL" in first and "1 UNKNOWN" in first
    assert "Scope and methodology" in first
    assert first.index("What needs attention") < first.index("Add SECURITY.md")
    assert first.index("Add SECURITY.md") < first.index("Could not read docs/restricted.md.")
    assert first.index("Retry at this commit.") < first.index("Control results")
    second = reader.pages[1].extract_text()
    assert "Findings" in second
    assert second.index("Criterion") < second.index("Decision") < second.index("README.md")
    assert snapshot.commit_sha in first and snapshot.commit_sha in markdown
    assert "2026-01-02T03:04:00+00:00" in first and "2026-01-02T03:04:00+00:00" in markdown
    for name, criterion, finding in assessment.controls:
        assert name in first
        assert criterion in content and finding.explanation in content
    assert "<note>Transcribe café recordings.</note>" in content
    assert "end of excerpt." in content
    assert all(f"{path} - Not found" in content for path in SECURITY_PATHS)
    assert "docs/subdirectory/candidate-114.md" in content
    assert "GitHub API rate limit reached." in content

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


def test_pdf_groups_unknowns_only_when_both_blocker_and_action_match():
    snapshot = RepositorySnapshot(Repository("example", "research"), "main", "a" * 40)
    timeout = "The model API timed out."
    rate_limit = "GitHub API rate limit reached."
    retry = "Retry the assessment."
    assessment = AssessmentResult(snapshot, (
        ("Documentation", "README", Finding("UNKNOWN", timeout, remediation=retry)),
        ("Licensing", "Approved license", Finding("UNKNOWN", rate_limit, remediation=retry)),
        ("Model Documentation", "Model card", Finding("UNKNOWN", timeout, remediation=retry)),
        ("AI Transparency", "Transparency", Finding("UNKNOWN", timeout, remediation="Verify the citation.")),
        ("Security", "Reporting policy", Finding("PASS", "A policy exists.")),
    ), ())
    reader = PdfReader(BytesIO(render_pdf(assessment)))
    first = " ".join(reader.pages[0].extract_text().split())
    assert "Documentation and Model Documentation" in first
    assert first.count(timeout) == 2
    assert first.count(rate_limit) == 1
    assert first.count(retry) == 2
    assert first.count("Verify the citation.") == 1


def test_short_coverage_groups_keep_both_paths_on_one_row():
    snapshot = RepositorySnapshot(Repository("example", "research"), "main", "a" * 40)
    coverage = ReviewCoverage(("README.md", "model-card.md"), (), (), (), ())
    result = AssessmentResult(snapshot, (), (), coverage=coverage)

    page = PdfReader(BytesIO(render_pdf(result))).pages[-1]
    assert "Reviewed in full README.md · model-card.md" in " ".join(page.extract_text().split())


def test_short_coverage_fits_with_five_typical_findings():
    from thndr_compliance.agent import CONTROL_DEFINITIONS
    from thndr_compliance.assessment import DOCUMENTATION_CRITERION, LICENSING_CRITERION, SECURITY_CRITERION

    snapshot = RepositorySnapshot(Repository("example", "transcriber"), "main", "a" * 40)
    card, transparency = CONTROL_DEFINITIONS
    readme = snapshot.file_url("README.md", line=1)
    card_url = snapshot.file_url("model-card.md", line=3)
    use_url = snapshot.file_url("model-card.md", line=12)
    limitation_url = snapshot.file_url("model-card.md", line=18)
    result = AssessmentResult(snapshot, (
        ("Documentation", DOCUMENTATION_CRITERION,
         Finding("PASS", "The README at the assessed commit contains non-whitespace text.", readme, "# Transcriber")),
        ("Licensing", LICENSING_CRITERION,
         Finding("PASS", "GitHub identifies the repository license as MIT.", snapshot.file_url("LICENSE"))),
        (card[1], card[2],
         Finding("PASS", "The model card describes the model's architecture, training data, and measured performance. "
                 "It also describes changes in recognition accuracy across several evaluation conditions.",
                 citations=(Citation(card_url, "Sequence-to-sequence speech recognition and translation model.",
                                     "model_card"),))),
        (transparency[1], transparency[2],
         Finding("PASS", "The card describes an intended use for transcription and identifies concrete limitations "
                 "including spurious output and lower accuracy for some languages.",
                 citations=(
                     Citation(use_url, "This model is intended for researchers studying how offline transcription "
                                       "systems generalize across recordings from different sources.", "intended_use"),
                     Citation(limitation_url, "The model can generate words that were absent from the source audio.",
                              "limitation"),
                 ))),
        ("Security", SECURITY_CRITERION, assess_security(snapshot, None)),
    ), (), coverage=ReviewCoverage(("README.md", "model-card.md"), (), (), (), ()))

    pages = PdfReader(BytesIO(render_pdf(result))).pages
    assert len(pages) == 2
    details = " ".join(pages[1].extract_text().split())
    assert "Findings" in details
    assert "Evidence coverage" in details
    assert "Reviewed in full README.md · model-card.md" in details
