from datetime import datetime, timezone

from thndr_compliance.agent import AssessmentResult
from thndr_compliance.assessment import Citation, Finding
from thndr_compliance.github import Repository, RepositorySnapshot
from thndr_compliance.report import render_markdown

SHA = "a" * 40


def test_report_uses_the_same_control_results_and_pinned_citations():
    snapshot = RepositorySnapshot(Repository("example", "research"), "main", SHA)
    first = snapshot.file_url("docs/usage.md", line=5)
    second = snapshot.file_url("docs/model.md", line=8)
    report = AssessmentResult(
        snapshot,
        (
            ("Documentation", "Nonempty README", Finding("PASS", "The README is readable.")),
            ("Licensing", "Approved license", Finding("FAIL", "Different license.", remediation="Review licensing.")),
            ("Model Documentation", "Model card", Finding("UNKNOWN", "No verified judgment.")),
            ("AI Transparency", "Use and limits", Finding(
                "PASS", "Both are documented.", citations=(
                    Citation(first, "Transcribe audio."),
                    Citation(second, "Accuracy falls on [overlapping speech](https://example.invalid)."),
                ),
            )),
            ("Security", "In-repo policy", Finding("FAIL", "No policy in the checked paths.")),
        ),
        (),
        assessed_at=datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc),
    )

    rendered = render_markdown(report)

    assert SHA in rendered
    assert "2026-01-02T03:04:00+00:00" in rendered
    assert rendered.count("## ") == 5
    for title, criterion, finding in report.controls:
        assert f"## {title}" in rendered
        assert criterion in rendered
        assert f"**Status** `{finding.status}`" in rendered
    assert first in rendered and second in rendered
    assert "Review licensing." in rendered
    assert "[overlapping speech](" not in rendered
