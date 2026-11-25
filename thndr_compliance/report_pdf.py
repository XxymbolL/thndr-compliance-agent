"""Render an editorial PDF directly from the frozen assessment result."""

from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlsplit

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, PageBreak, PageTemplate, Paragraph, Table, TableStyle,
)

from thndr_compliance.agent import AssessmentResult
from thndr_compliance.report import (
    COVERAGE_DESCRIPTION,
    REPORT_TITLE,
    SCOPE_AND_METHOD,
    STATUS_DEFINITIONS,
    citation_label,
    report_citations,
    status_counts,
    summary_action,
)

INK = HexColor("#253443")
MUTED = HexColor("#4f5d68")
RULE = HexColor("#d4dbe2")
PALE = HexColor("#eef1f4")
LINK = "#205579"
FONT = "ReportVera"
BOLD = "ReportVeraBold"
MARGIN = 19 * mm
CONTENT_WIDTH = A4[0] - 2 * MARGIN
STATUS_COLORS = {"PASS": "#23523b", "FAIL": "#833832", "UNKNOWN": "#684e19"}


@lru_cache(maxsize=1)
def _glyphs() -> frozenset[int]:
    fonts = Path(reportlab.__file__).with_name("fonts")
    regular = TTFont(FONT, str(fonts / "Vera.ttf"))
    bold = TTFont(BOLD, str(fonts / "VeraBd.ttf"))
    pdfmetrics.registerFont(regular)
    pdfmetrics.registerFont(bold)
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD)
    return frozenset(regular.face.charWidths.keys() & bold.face.charWidths.keys())


def _text(value: str) -> str:
    glyphs = _glyphs()
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    printable = "".join(
        character if character in "\n\t" or ord(character) in glyphs else f"[U+{ord(character):04X}]"
        for character in value
    )
    return escape(printable).replace("\n", "<br/>")


def _link(label: str, url: str) -> str:
    if not url.startswith("https://github.com/"):
        return _text(label)
    return f'<link href="{escape(url)}" color="{LINK}"><u>{_text(label)}</u></link>'


def _source_location(url: str) -> str:
    parts = urlsplit(url)
    file_path = parts.path.split("/", 5)[-1]
    return unquote(file_path) + (f"#{parts.fragment}" if parts.fragment else "")


def _status(status: str) -> str:
    return f'<font color="{STATUS_COLORS[status]}"><b>{status}</b></font>'


def _styles() -> dict[str, ParagraphStyle]:
    body = ParagraphStyle("Body", fontName=FONT, fontSize=10.2, leading=14.8,
                          textColor=INK, spaceAfter=7, splitLongWords=True)
    return {
        "body": body,
        "detail": ParagraphStyle("Detail", parent=body, leading=13.8, spaceAfter=4),
        "title": ParagraphStyle("Title", parent=body, fontName=BOLD, fontSize=24, leading=29, spaceAfter=10),
        "repository": ParagraphStyle("Repository", parent=body, fontSize=13, leading=17, spaceAfter=14),
        "section": ParagraphStyle("Section", parent=body, fontName=BOLD, fontSize=16, leading=21,
                                  spaceBefore=15, spaceAfter=7, keepWithNext=True),
        "finding": ParagraphStyle("Finding", parent=body, fontName=BOLD, fontSize=12, leading=16,
                                  spaceBefore=7, spaceAfter=3, keepWithNext=True),
        "criterion": ParagraphStyle("Criterion", parent=body, textColor=MUTED, spaceAfter=3,
                                    leading=13.8, keepWithNext=True),
        "label": ParagraphStyle("Label", parent=body, fontName=BOLD, fontSize=9, leading=13,
                                spaceBefore=2, spaceAfter=2, keepWithNext=True),
        "small": ParagraphStyle("Small", parent=body, fontSize=9, leading=13, spaceAfter=3),
        "coverage_intro": ParagraphStyle("CoverageIntro", parent=body, spaceAfter=4, keepWithNext=True),
        "coverage": ParagraphStyle("Coverage", parent=body, fontSize=9, leading=12.5, spaceAfter=2),
        "quote": ParagraphStyle("Quote", parent=body, fontSize=9.5, leading=13.8,
                                leftIndent=11, textColor=MUTED, spaceAfter=4, allowOrphans=1, allowWidows=1),
        "cell": ParagraphStyle("Cell", parent=body, fontSize=9.5, leading=13, spaceAfter=0),
        "count": ParagraphStyle("Count", parent=body, fontName=BOLD, fontSize=11, leading=16, spaceAfter=9),
    }


def _overview(result: AssessmentResult, styles: dict[str, ParagraphStyle]) -> list[Flowable]:
    snapshot = result.snapshot
    slug = snapshot.repository.full_name
    repository = f"https://github.com/{slug}"
    permalink = f"{repository}/tree/{snapshot.commit_sha}"
    rows = [[Paragraph(f"<b>{label}</b>", styles["cell"]) for label in ("Control", "Status", "Next action")]]
    for title, _, finding in result.controls:
        rows.append([
            Paragraph(_text(title), styles["cell"]),
            Paragraph(_status(finding.status), styles["cell"]),
            Paragraph(_text(" ".join(summary_action(finding).split())), styles["cell"]),
        ])
    table = Table(rows, colWidths=(140, 75, CONTENT_WIDTH - 215), repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("LINEBELOW", (0, 0), (-1, -1), 0.45, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    totals = " / ".join(f"{count} {_status(status)}" for status, count in status_counts(result).items())
    story = [
        Paragraph(REPORT_TITLE, styles["title"]),
        Paragraph(_link(slug, repository), styles["repository"]),
        Paragraph(f"<b>Default branch</b> {_text(snapshot.default_branch)}", styles["small"]),
        Paragraph(f"<b>Assessed commit</b> {_link(snapshot.commit_sha, permalink)}", styles["small"]),
        Paragraph(f"<b>Assessed at</b> {_text(result.assessed_at.isoformat(timespec='seconds'))}", styles["small"]),
        Paragraph("Summary", styles["section"]),
        Paragraph(totals, styles["count"]),
        table,
        Paragraph("Scope and methodology", styles["section"]),
    ]
    story.extend(Paragraph(_text(paragraph), styles["body"]) for paragraph in SCOPE_AND_METHOD)
    story.extend(Paragraph(f"{_status(status)} means {_text(definition)}", styles["small"])
                 for status, definition in STATUS_DEFINITIONS.items())
    return story


def _findings(result: AssessmentResult, styles: dict[str, ParagraphStyle]) -> list[Flowable]:
    story = [Paragraph("Findings", styles["section"])]
    for title, criterion, finding in result.controls:
        story.extend([
            Paragraph(f"{_text(title)} <font size='9'>/ {_status(finding.status)}</font>", styles["finding"]),
            Paragraph(_text(criterion), styles["criterion"]),
            Paragraph(_text(" ".join(finding.explanation.split())), styles["detail"]),
        ])
        if finding.missing_paths:
            story.append(Paragraph("Paths checked at the assessed commit", styles["label"]))
            story.extend(Paragraph(f"{_text(path)} - Not found", styles["small"]) for path in finding.missing_paths)
        for number, citation in enumerate(report_citations(finding), 1):
            label = f"{citation_label(citation, number)} / {_source_location(citation.source_url)}"
            if citation.quote:
                story.append(Paragraph(_link(label, citation.source_url), styles["label"]))
                story.append(Paragraph(_text(citation.quote), styles["quote"]))
            else:
                story.append(Paragraph(_link(label, citation.source_url), styles["small"]))
        if finding.remediation:
            story.append(Paragraph(f"<b>Next step</b> {_text(finding.remediation)}", styles["small"]))
        if finding.retest:
            story.append(Paragraph(f"<b>Retest</b> {_text(finding.retest)}", styles["small"]))
    return story


def _coverage(result: AssessmentResult, styles: dict[str, ParagraphStyle]) -> list[Flowable]:
    if result.coverage is None:
        return []
    story = [Paragraph("Evidence coverage", styles["section"]),
             Paragraph(COVERAGE_DESCRIPTION, styles["coverage_intro"])]
    sections = result.coverage.sections()
    if not sections:
        story.append(Paragraph("No candidate documents were found.", styles["small"]))
    for label, items in sections:
        story.append(Paragraph(_text(label), styles["label"]))
        story.extend(Paragraph(_text(item), styles["coverage"]) for item in items)
    return story


def render_pdf(result: AssessmentResult) -> bytes:
    """Return the report as PDF bytes with no evidence or model requests."""
    _glyphs()
    styles = _styles()
    output = BytesIO()
    def print_footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.55)
        canvas.line(MARGIN, 13 * mm, A4[0] - MARGIN, 13 * mm)
        canvas.setFont(FONT, 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN, 8.5 * mm, f"Thndr Compliance  /  {result.snapshot.commit_sha[:7]}")
        canvas.drawRightString(A4[0] - MARGIN, 8.5 * mm, str(doc.page))
        canvas.restoreState()

    document = BaseDocTemplate(output, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                               topMargin=MARGIN, bottomMargin=18 * mm, title=REPORT_TITLE,
                               author="Thndr Compliance")
    frame = Frame(MARGIN, document.bottomMargin, CONTENT_WIDTH, document.height,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    document.addPageTemplates(PageTemplate(id="assessment", frames=[frame], onPage=print_footer))
    story = [*_overview(result, styles), PageBreak(), *_findings(result, styles), *_coverage(result, styles)]
    document.build(story)
    return output.getvalue()
