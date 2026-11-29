"""Render an editorial PDF directly from the frozen assessment result."""

from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlsplit

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, HRFlowable, PageBreak, PageTemplate, Paragraph, Table, TableStyle,
)

from thndr_compliance.assessment import AssessmentResult
from thndr_compliance.report import (
    CITATION_LABELS,
    COVERAGE_DESCRIPTION,
    coverage_entries,
    REPORT_TITLE,
    SCOPE_AND_METHOD,
    STATUS_DEFINITIONS,
    report_citations,
    status_counts,
    summary_action,
)

INK = HexColor("#22292e")
MUTED = HexColor("#4d5862")
RULE = HexColor("#c3ccd4")
NAVY = HexColor("#1b3651")
# Adobe release tags 3.052R and 4.005R. The matching OFL notices ship alongside the fonts.
SANS = "SourceSans3-Regular"
SEMIBOLD = "SourceSans3-Semibold"
SERIF = "SourceSerif4-Regular"
MARGIN = 22 * mm
CONTENT_WIDTH = A4[0] - 2 * MARGIN


@lru_cache(maxsize=1)
def _glyphs() -> frozenset[int]:
    fonts = Path(__file__).with_name("fonts")
    regular, bold, serif = (TTFont(name, str(fonts / f"{name}.ttf")) for name in (SANS, SEMIBOLD, SERIF))
    for font in (regular, bold, serif):
        pdfmetrics.registerFont(font)
    pdfmetrics.registerFontFamily(SANS, normal=SANS, bold=SEMIBOLD)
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
    return f'<link href="{escape(url)}" color="{NAVY.hexval()}"><u>{_text(label)}</u></link>'


def _source_location(url: str) -> str:
    parts = urlsplit(url)
    path = unquote(parts.path.split("/", 5)[-1])
    start, _, end = parts.fragment.removeprefix("L").partition("-L")
    if start.isdigit() and end.isdigit():
        return f"{path}, lines {start}–{end}"
    return f"{path}, line {start}" if start.isdigit() and not end else path


def _styles() -> dict[str, ParagraphStyle]:
    body = ParagraphStyle("Body", fontName=SANS, fontSize=11, leading=14.2,
                          textColor=INK, spaceAfter=6, splitLongWords=True)
    return {
        "body": body,
        "masthead": ParagraphStyle("Masthead", parent=body, fontName=SEMIBOLD, textColor=NAVY,
                                   fontSize=10, leading=13, spaceAfter=6),
        "title": ParagraphStyle("Title", parent=body, fontName=SERIF, fontSize=38, leading=40, spaceAfter=12),
        "repository": ParagraphStyle("Repository", parent=body, fontSize=15, leading=18, spaceAfter=10),
        "metadata": ParagraphStyle("Metadata", parent=body, fontSize=10, leading=13, spaceAfter=0),
        "section": ParagraphStyle("Section", parent=body, fontName=SEMIBOLD, fontSize=18, leading=22,
                                  spaceBefore=12, spaceAfter=6, keepWithNext=True),
        "minor": ParagraphStyle("Minor", parent=body, fontName=SEMIBOLD, textColor=NAVY,
                                fontSize=12, leading=15, spaceBefore=9, spaceAfter=4, keepWithNext=True),
        "count": ParagraphStyle("Count", parent=body, textColor=NAVY, fontSize=11,
                                leading=23, spaceAfter=8),
        "action_heading": ParagraphStyle("ActionHeading", parent=body, fontName=SEMIBOLD,
                                         spaceAfter=1, keepWithNext=True),
        "finding": ParagraphStyle("Finding", parent=body, fontName=SEMIBOLD, fontSize=14, leading=17,
                                  spaceAfter=3, keepWithNext=True),
        "criterion": ParagraphStyle("Criterion", parent=body, textColor=MUTED, spaceAfter=2,
                                    keepWithNext=True),
        "detail": ParagraphStyle("Detail", parent=body, spaceAfter=3),
        "label": ParagraphStyle("Label", parent=body, fontName=SEMIBOLD, fontSize=10, leading=13.2,
                                spaceAfter=2, keepWithNext=True),
        "small": ParagraphStyle("Small", parent=body, fontSize=10, leading=13.2, spaceAfter=2),
        "coverage_intro": ParagraphStyle("CoverageIntro", parent=body, keepWithNext=True),
        "quote": ParagraphStyle("Quote", parent=body, fontSize=10, leading=13.2, leftIndent=11,
                                textColor=MUTED, spaceAfter=4, allowOrphans=1, allowWidows=1),
        "cell": ParagraphStyle("Cell", parent=body, fontSize=10.5, leading=13, spaceAfter=0),
    }


def _rule(*, thickness: float = 0.45, color=RULE, before: float = 5, after: float = 4) -> HRFlowable:
    rule = HRFlowable(width="100%", thickness=thickness, color=color, spaceBefore=before, spaceAfter=after)
    rule.keepWithNext = True
    return rule


def _attention(result: AssessmentResult, styles: dict[str, ParagraphStyle]) -> list[Flowable]:
    actions = []
    blocked: dict[tuple[str, str], list[str]] = {}
    for control in result.controls:
        finding = control.finding
        action = " ".join(summary_action(finding).split())
        reason = " ".join(finding.explanation.split())
        if finding.status == "FAIL":
            actions.append(("FAIL", control.name, action or reason))
        elif finding.status == "UNKNOWN":
            blocked.setdefault((reason, action), []).append(control.name)
    for (reason, action), titles in blocked.items():
        names = " and ".join(titles) if len(titles) <= 2 else ", ".join(titles[:-1]) + f", and {titles[-1]}"
        actions.append(("UNKNOWN", names, " ".join(part for part in (reason, action) if part)))
    if not actions:
        return []
    story = [Paragraph("What needs attention", styles["minor"])]
    for status, names, detail in actions:
        story.extend([
            Paragraph(f'{_text(names)} <font color="{NAVY.hexval()}" size="9">&nbsp;&nbsp;{status}</font>',
                      styles["action_heading"]),
            Paragraph(_text(detail), styles["body"]),
        ])
    return story


def _overview(result: AssessmentResult, styles: dict[str, ParagraphStyle]) -> list[Flowable]:
    snapshot = result.snapshot
    slug = snapshot.repository.full_name
    repository = f"https://github.com/{slug}"
    permalink = f"{repository}/tree/{snapshot.commit_sha}"
    metadata = Table([[
        Paragraph(f"<b>Assessed commit</b><br/>{_link(snapshot.commit_sha, permalink)}", styles["metadata"]),
        Paragraph(f"<b>Assessed at</b><br/>{_text(result.assessed_at.isoformat(timespec='seconds'))}",
                  styles["metadata"]),
        Paragraph(f"<b>Default branch</b><br/>{_text(snapshot.default_branch)}", styles["metadata"]),
    ]], colWidths=(CONTENT_WIDTH * 0.45, CONTENT_WIDTH * 0.32, CONTENT_WIDTH * 0.23), hAlign="LEFT")
    metadata.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    rows = [[Paragraph(f"<b>{label}</b>", styles["cell"]) for label in ("Control", "Status")]]
    for control in result.controls:
        rows.append([
            Paragraph(_text(control.name), styles["cell"]),
            Paragraph(f"<b>{control.finding.status}</b>", styles["cell"]),
        ])
    table = Table(rows, colWidths=(CONTENT_WIDTH - 104, 104), repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.65, NAVY),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    totals = " &nbsp;&nbsp; / &nbsp;&nbsp; ".join(
        f'<b><font size="19">{count}</font> {status}</b>' for status, count in status_counts(result).items()
    )
    story = [
        Paragraph("THNDR COMPLIANCE", styles["masthead"]),
        _rule(thickness=1, color=NAVY, before=0, after=14),
        Paragraph(REPORT_TITLE.replace(" assessment", "<br/>assessment"), styles["title"]),
        Paragraph(_link(slug, repository), styles["repository"]),
        metadata,
        Paragraph("Summary", styles["section"]),
        Paragraph(totals, styles["count"]),
        *_attention(result, styles),
        Paragraph("Control results", styles["minor"]),
        table,
        Paragraph("Scope and methodology", styles["section"]),
    ]
    story.extend(Paragraph(_text(paragraph), styles["body"]) for paragraph in SCOPE_AND_METHOD)
    story.extend(Paragraph(f"<b>{status}</b> means {_text(definition)}", styles["small"])
                 for status, definition in STATUS_DEFINITIONS.items())
    return story


def _findings(result: AssessmentResult, styles: dict[str, ParagraphStyle]) -> list[Flowable]:
    story = [Paragraph("Findings", styles["section"])]
    for control in result.controls:
        finding = control.finding
        story.extend([
            _rule(before=3, after=3),
            Paragraph(f'{_text(control.name)} <font color="{NAVY.hexval()}" size="10">&nbsp;&nbsp;{finding.status}</font>',
                      styles["finding"]),
            Paragraph(f"<b>Criterion</b> {_text(control.criterion)}", styles["criterion"]),
            Paragraph(f"<b>Decision</b> {_text(' '.join(finding.explanation.split()))}", styles["detail"]),
        ])
        if finding.missing_paths:
            story.append(Paragraph("Paths checked at the assessed commit", styles["label"]))
            story.extend(Paragraph(f"{_text(path)} - Not found", styles["small"]) for path in finding.missing_paths)
        for citation in report_citations(finding):
            location = _source_location(citation.source_url)
            kind = CITATION_LABELS.get(citation.kind)
            label = f"{kind} · {location}" if kind else location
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
    entries = coverage_entries(result)
    if not entries:
        return []
    story = [Paragraph("Evidence coverage", styles["section"]),
             Paragraph(COVERAGE_DESCRIPTION, styles["coverage_intro"])]
    for name, coverage in entries:
        if name is not None:
            story.append(Paragraph(_text(name), styles["label"]))
        sections = coverage.sections()
        if not sections:
            story.append(Paragraph("No candidate documents were found.", styles["small"]))
        for label, items in sections:
            if len(items) <= 2:
                details = " · ".join(items)
                story.append(Paragraph(f"<b>{_text(label)}</b>&nbsp;&nbsp; {_text(details)}", styles["small"]))
            else:
                story.append(Paragraph(_text(label), styles["label"]))
                story.extend(Paragraph(_text(item), styles["small"]) for item in items)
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
        canvas.setFont(SANS, 9)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN, 8.5 * mm, f"Thndr Compliance   /   {result.snapshot.commit_sha[:7]}")
        canvas.drawRightString(A4[0] - MARGIN, 8.5 * mm, f"{doc.page}")
        canvas.restoreState()

    document = BaseDocTemplate(output, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                               topMargin=MARGIN, bottomMargin=MARGIN, title=REPORT_TITLE,
                               author="Thndr Compliance")
    frame = Frame(MARGIN, document.bottomMargin, CONTENT_WIDTH, document.height,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    document.addPageTemplates(PageTemplate(id="assessment", frames=[frame], onPage=print_footer))
    story = [*_overview(result, styles), PageBreak(), *_findings(result, styles), *_coverage(result, styles)]
    document.build(story)
    return output.getvalue()
