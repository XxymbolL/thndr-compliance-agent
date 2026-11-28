from datetime import datetime, timezone

from thndr_compliance.assessment import AssessmentResult, Citation, ControlResult, Finding, assess_security
from thndr_compliance.github import SECURITY_PATHS, Repository, RepositorySnapshot
from thndr_compliance.report import render_markdown

SHA = "a" * 40


def test_report_uses_the_same_control_results_and_pinned_citations():
    snapshot = RepositorySnapshot(Repository("example", "research"), "main", SHA)
    first = snapshot.file_url("docs/usage.md", line=5)
    second = snapshot.file_url("docs/model.md", line=8) + "-L10"
    report = AssessmentResult(
        snapshot,
        (
            ControlResult("Documentation", "Nonempty README", Finding("PASS", "The README is readable.")),
            ControlResult("Licensing", "Approved license", Finding("FAIL", "Different license.", remediation="Review licensing.")),
            ControlResult("Model Documentation", "Model card", Finding("UNKNOWN", "No verified judgment.")),
            ControlResult("AI Transparency", "Use and limits", Finding(
                "PASS", "Both are documented.", citations=(
                    Citation(first, "Transcribe audio.", "intended_use"),
                    Citation(second, "Limits\n\nAccuracy falls on [overlapping speech](https://example.invalid).",
                             "limitation"),
                ),
            )),
            ControlResult("Security", "In-repo policy", assess_security(snapshot, None)),
        ),
        (),
        assessed_at=datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc),
    )

    rendered = render_markdown(report)

    assert SHA in rendered
    assert "2026-01-02T03:04:00+00:00" in rendered
    assert "## Summary" in rendered
    assert "2 PASS · 2 FAIL · 1 UNKNOWN" in rendered
    assert "| Model Documentation | `UNKNOWN` |" in rendered
    assert "## Scope and methodology" in rendered
    assert "GitHub REST" in rendered
    assert "`UNKNOWN` means" in rendered
    for title, criterion, finding in report.controls:
        assert f"## {title}" in rendered
        assert criterion in rendered
        assert f"**Status** `{finding.status}`" in rendered
    assert f"[Intended use]({first})" in rendered
    assert f"[Limitation]({second})" in rendered
    assert "\n>\n" in rendered
    assert "Review licensing." in rendered
    assert all(f"`{path}` — Not found" in rendered for path in SECURITY_PATHS)
    assert "Re-run the assessment at the commit that adds the policy." in rendered
    assert "[overlapping speech](" not in rendered
