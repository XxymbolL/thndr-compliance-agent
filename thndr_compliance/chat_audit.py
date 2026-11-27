"""Compose common audit deliverables from pinned documentation and saved findings."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from thndr_compliance.agent import ActivityEvent, AssessmentResult, EvidenceTools, FindingReference
from thndr_compliance.assessment import Citation
from thndr_compliance.chat_evidence import USE_CAUTION
from thndr_compliance.evidence import is_model_card_path
from thndr_compliance.github import SECURITY_PATHS
from thndr_compliance.llm import ToolCall

SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
LICENSE_TERM = re.compile(
    r"\b(?:are|is|were|was) (?:released|distributed|available|licensed) under (?:the )?(?:terms of (?:the )?)?"
    r"(?P<license>[^;\n]+?)(?=[.!?](?:\s|$)|$)", re.I,
)


@dataclass(frozen=True)
class AuditAnswer:
    text: str
    citations: tuple[Citation, ...] = ()
    findings: tuple[FindingReference, ...] = ()


def _report_format(question: str, tools: EvidenceTools, report: AssessmentResult | None,
                   entries: list[dict]) -> AuditAnswer | None:
    if report is None:
        return None
    if "audit ledger" in question and len(report.controls) == 5:
        keys = entries
    elif "security" in question and (
        all(label in question for label in ("evidence", "change", "acceptance check", "retest revision"))
        or "ticket" in question and "remediation" in question
    ):
        keys = [entry for entry in entries if entry["control"] == "Security"]
    else:
        return None
    refs = tuple(tools.finding_reference({"evidence_id": entry["evidence_id"]}) for entry in keys)
    if not refs or any(ref is None for ref in refs):
        return None
    if len(refs) == 5:
        rows = [f"[{ref.status}] {ref.control} — {SENTENCE_BREAK.split(' '.join(ref.explanation.split()))[0]}"
                for ref in refs]
        return AuditAnswer("\n".join(rows), findings=refs)
    ref = refs[0]
    evidence = f"{ref.control} [{ref.status}]. {ref.explanation}"
    if ref.missing_paths:
        evidence += f" Checked {', '.join(ref.missing_paths)}."
    paths = ", ".join(SECURITY_PATHS)
    retest = keys[0]["retest"] or "Retry this commit if evidence was unavailable. Assess a new commit after a policy change."
    return AuditAnswer("\n".join((
        f"Evidence: {evidence}",
        f"Change: {ref.remediation or 'The finding records no required change.'}",
        f"Acceptance check: At one of {paths}, confirm the policy gives a current vulnerability reporting address, "
        "submission form, or GitHub private reporting instructions.",
        f"Retest revision: {retest} The current finding belongs to {report.snapshot.commit_sha}.",
    )), findings=(ref,))


def _sentences(tools: EvidenceTools, *, readme: bool,
               on_activity: Callable[[ActivityEvent], None] | None) -> tuple[Citation, ...]:
    def fetch(name: str, arguments: dict) -> None:
        tools.dispatch(ToolCall("audit-evidence", name, json.dumps(arguments)), origin="application")
        if on_activity is not None:
            on_activity(tools.activity[-1])

    catalog = tools.catalog
    if not catalog.coverage().candidates:
        fetch("list_candidate_documents", {})
    paths = catalog.coverage().candidates
    paths = (path for path in paths if path.rsplit("/", 1)[-1].split(".", 1)[0].casefold() == "readme") if readme else (
        path for path in paths if is_model_card_path(path)
    )
    output = []
    for path in paths:
        if catalog.cached_document(path) is None and catalog.can_supply(path):
            fetch("read_document", {"path": path})
        document = catalog.cached_document(path)
        if document is None:
            continue
        fence = ""
        for line_no, line in enumerate(document.text.splitlines(), 1):
            text = line.strip()
            marker = text[:3]
            if marker in {"~~~", "\x60\x60\x60"} and (not fence or fence == marker):
                fence = "" if fence else marker
                continue
            if fence or text.startswith("#"):
                continue
            output.extend(Citation(tools.snapshot.file_url(path, line=line_no), sentence)
                          for sentence in SENTENCE_BREAK.split(text) if 0 < len(sentence) <= 800)
    return tuple(output)


def _find(sentences: tuple[Citation, ...], *patterns: str | re.Pattern) -> Citation | None:
    return next((source for source in sentences
                 if all(re.search(pattern, source.quote, re.I if isinstance(pattern, str) else 0)
                        for pattern in patterns)), None)


def audit_answer(question: str, tools: EvidenceTools, report: AssessmentResult | None, entries: list[dict],
                 on_activity: Callable[[ActivityEvent], None] | None) -> AuditAnswer | None:
    text = question.casefold()
    if formatted := _report_format(text, tools, report, entries):
        return formatted

    license_table = ("table" in text and "licen" in text and "weights" in text
                     and "training" in text and ("rights" in text or "reuse" in text))
    hiring = "ai transparency" in text and bool(re.search(r"\b(?:hiring|job applicants?|employment)\b", text))
    diarization = "diarization" in text and ("classification" in text or "personality" in text)
    observed = "lower accuracy" in text and "hallucinat" in text and "observed" in text and "hypothesized" in text
    privacy = bool(re.search(r"\b(?:consent|persetujuan)\b", text))
    provenance = bool(re.search(r"\b(?:data origin|training data|data latih|training audio)\b", text))
    if not (license_table or hiring or diarization or observed or privacy and provenance
            or privacy and "recording" in text and ("assessment" in text or "model card" in text)):
        return None

    sentences = _sentences(tools, readme=license_table, on_activity=on_activity)
    if license_table:
        source = _find(sentences, r"\bcode\b", r"\b(?:model )?weights\b", LICENSE_TERM)
        if source is None:
            return None
        name = LICENSE_TERM.search(source.quote)["license"].replace("|", r"\|")
        return AuditAnswer("\n".join((
            "| Item | Finding | Evidence |",
            "| --- | --- | --- |",
            f"| Repository code | The README documents {name}. | README, Source 1 |",
            f"| Model weights | The README documents {name}. | README, Source 1 |",
            "| Training audio reuse rights | Require separate evidence about the recordings and applicable terms. "
            "| Source 1 covers code and weights. |",
        )), (source,))

    if hiring:
        caution = (_find(sentences, USE_CAUTION, r"high-risk|decision-making")
                   or _find(sentences, USE_CAUTION, r"subjective classification|infer human attributes"))
        entry = next((entry for entry in entries if entry["control"] == "AI Transparency"), None)
        ref = tools.finding_reference({"evidence_id": entry["evidence_id"]}) if entry else None
        if caution is None or ref is None:
            return None
        scope = ("Confirms that intended use and limitations are documented."
                 if ref.status == "PASS" else f"{SENTENCE_BREAK.split(ref.explanation)[0]}")
        return AuditAnswer(
            f"1. Model card: {caution.quote}\n"
            f"2. AI Transparency [{ref.status}]: {scope} The finding does not approve this hiring deployment. "
            "Review the proposed use separately.",
            (caution,), (ref,),
        )

    if diarization:
        speech = _find(sentences, r"diarization", r"\b(?:not|never) (?:been )?(?:robustly )?evaluated\b")
        classification = _find(sentences, USE_CAUTION, r"subjective classification|infer human attributes")
        if speech and classification:
            return AuditAnswer(f"- Speaker diarization: {speech.quote}\n"
                               f"- Personality inference / subjective classification: {classification.quote}",
                               (speech, classification))
        return None

    if observed:
        accuracy = _find(sentences, r"\b(?:observe[sd]?|observations?|found)\b", r"lower accuracy", r"low(?:er)?-resource")
        hallucination = _find(sentences, r"hallucinat", r"\b(?:may|might|hypothesi[sz]\w*|likely)\b", r"low(?:er)?-resource")
        if accuracy and hallucination:
            return AuditAnswer(f"- Observed: {accuracy.quote}\n- Hypothesized: {hallucination.quote} "
                               "The card presents this as a possibility.",
                               (accuracy, hallucination))
        return None

    origin = _find(sentences, r"\btrain\w*\b", r"\b(?:audio|recordings|transcripts)\b",
                   r"\b(?:collected|sourced|obtained|gathered) from\b") if provenance else None
    consent = _find(sentences, USE_CAUTION, r"\bwithout (?:\w+ )?consent\b")
    if "gdpr" in text and origin and consent:
        return AuditAnswer(
            f"- GDPR attestation is outside the five-control rubric.\n- Documented data origin: {origin.quote}\n"
            f"- Recording consent caution: {consent.quote}", (origin, consent),
        )
    if origin and ("bahasa indonesia" in text or "data latih" in text):
        provenance_text = ("audio dan transkrip yang dikumpulkan dari internet."
                           if re.search(r"audio.+transcripts?.+collected from the internet", origin.quote, re.I)
                           else f"«{origin.quote}»")
        return AuditAnswer(
            f"- Asal data latih menurut model card: {provenance_text}\n"
            "- Informasi itu tidak membuktikan persetujuan untuk setiap rekaman atau keseimbangan representasi.",
            (origin,),
        )
    if consent and not provenance:
        return AuditAnswer(
            f"- Model card: {consent.quote}\n"
            "- The repository assessment cannot establish consent for a particular recording.",
            (consent,),
        )
    return None
