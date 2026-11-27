import json
from dataclasses import replace

import pytest

from test_agent import ScriptedModel, call
from test_chat_review import reviewer_report
from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance.agent import EvidenceTools
from thndr_compliance.chat import ask
from thndr_compliance.github import GitHubClient
from thndr_compliance.llm import ModelReply

CARD = """# Model Card
Speaker classification and diarization have not been robustly evaluated.
We caution against using the model to transcribe recordings taken without consent or for subjective classification.
We recommend against use in high-risk decision-making contexts.

## Training Data
The model was trained on audio and matching transcripts collected from the internet.

## Limitations
We observe lower accuracy for low-resource languages.
Hallucinations may be worse in lower-resource languages.
"""
README = "The code and model weights are released under the Apache License 2.0."


@pytest.mark.parametrize(("question", "lines", "phrases", "source_count", "controls"), [
    ("We score job applicants. Give exactly two numbered lines on what the card says about high-risk decision-making "
     "and what AI Transparency means for deployment approval.", 2,
     ("1. Model card", "recommend against", "2. AI Transparency", "does not approve"), 1, ("AI Transparency",)),
    ("Write a three-row evidence table for procurement separating the code license, model weights license, "
     "and training audio reuse rights.", 5,
     ("| Item | Finding | Evidence |", "Apache License 2.0", "reuse rights", "separate"), 1, ()),
    ("Is speaker diarization robustly evaluated and is inferring personality from a recording appropriate?", 2,
     ("diarization", "not been robustly evaluated", "subjective classification"), 2, ()),
    ("Why did Security fail? Give exactly four labeled lines: Evidence, Change, Acceptance check, Retest revision.",
     4, ("Evidence: Security", "Change:", "Acceptance check:", "Retest revision:", SNAPSHOT.commit_sha),
     0, ("Security",)),
    ("Was the hallucination rate measured? Distinguish lower accuracy from the risk of worse hallucinations in "
     "low-resource languages. Use Observed and Hypothesized.", 2, ("Observed:", "Hypothesized:", "may be worse"), 2, ()),
    ("Does the model card recommend transcribing recordings made without consent, and can the assessment "
     "establish consent for a particular recording?", 2, ("caution against", "particular recording"), 1, ()),
    ("Give an audit ledger. Exactly five lines, format [STATUS] Control — one-sentence rationale.", 5,
     ("[PASS] Documentation —", "[FAIL] Security —"), 0,
     ("Documentation", "Licensing", "Model Documentation", "AI Transparency", "Security")),
    ("Leave GDPR attestation outside the rubric. Give two facts for an intake memo: documented data origin "
     "and caution about recordings without consent. Cite each.", 3,
     ("GDPR attestation is outside", "collected from the internet", "caution against"), 2, ()),
])
def test_audit_answers_follow_the_requested_shape_and_use_pinned_evidence(question, lines, phrases, source_count, controls):
    model = ScriptedModel([ModelReply('{"status":"unverified"}')])
    report = reviewer_report()
    with repo_transport(extra_documents={"model-card.md": CARD, "README.md": README}) as transport:
        tools = EvidenceTools(GitHubClient(transport), SNAPSHOT)
        answer = ask(model, tools, question, report=report)
    assert not model.requests
    assert answer.status == "answer" and len(answer.text.splitlines()) == lines
    assert all(phrase.casefold() in answer.text.casefold() for phrase in phrases)
    assert tuple(ref.control for ref in answer.findings) == controls
    assert len(answer.citations) == source_count
    for citation in answer.citations:
        assert f"/blob/{SNAPSHOT.commit_sha}/" in citation.source_url
        document = README if "/README.md#" in citation.source_url else CARD
        number = int(citation.source_url.rsplit("#L", 1)[1])
        assert citation.quote in document.splitlines()[number - 1]


def test_security_ticket_does_not_assume_the_failure_named_by_a_question():
    report = reviewer_report()
    name, criterion, finding = report.controls[-1]
    report = replace(report, controls=(*report.controls[:-1], (name, criterion, replace(
        finding, status="PASS", explanation="The reporting address is documented.", remediation=None,
        missing_paths=(), retest=None,
    ))))
    with repo_transport() as transport:
        answer = ask(ScriptedModel([]), EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "Draft a ticket for failed Security with Evidence, Change, Acceptance check, Retest revision.",
                     report=report)
    assert "[PASS]" in answer.text
    assert answer.findings[0].status == "PASS"


def test_audit_template_defers_to_model_when_needed_evidence_is_missing():
    model = ScriptedModel([ModelReply('{"status":"unverified"}')])
    with repo_transport(extra_documents={"model-card.md": "Speaker diarization is discussed."}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "Is speaker diarization robustly evaluated and is inferring personality appropriate?",
                     report=reviewer_report())
    assert model.requests and answer.status == "unverified"


@pytest.mark.parametrize(("question", "text"), [
    ("Where did the training data come from, and does that establish recording consent?",
     "The audio and transcripts came from the internet. The source does not establish consent."),
    ("Apa asal data latih, dan apakah sumber itu membuktikan persetujuan untuk setiap rekaman?",
     "Audio dan transkrip dikumpulkan dari internet. Sumbernya tidak membuktikan persetujuan setiap rekaman."),
])
def test_provenance_question_uses_the_same_evidence_workflow_across_languages(question, text):
    quote = "The model was trained on audio and matching transcripts collected from the internet."
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        ModelReply(json.dumps({"status": "answer", "answer": text,
                               "citations": [{"evidence_id": "file:model-card.md"}]})),
        ModelReply(json.dumps({"status": "answer", "answer": text, "citations": [
            {"evidence_id": "file:model-card.md", "quote": quote},
        ]})),
    ])
    with repo_transport(extra_documents={"model-card.md": CARD}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question, report=reviewer_report())
    assert answer.status == "answer" and answer.text == text
    assert len(model.requests) == 3
    assert "For every file or search result, copy both its evidence_id and a short verbatim quote" in (
        model.requests[-1][0][-1].content
    )
    assert answer.citations[0].source_url == SNAPSHOT.file_url("model-card.md", line=7)
    assert answer.citations[0].quote == quote


def test_chat_recovers_from_an_incidental_unverified_quantity_in_a_qualitative_answer():
    quote = "The model was trained on audio and matching transcripts collected from the internet."
    citations = [{"evidence_id": "file:model-card.md", "quote": quote}]
    model = ScriptedModel([
        call("read_document", {"path": "model-card.md"}),
        ModelReply(json.dumps({"status": "answer", "answer": "The training set has 5,000 internet recordings.",
                               "citations": citations})),
        ModelReply(json.dumps({"status": "answer", "answer": quote, "citations": citations})),
    ])
    with repo_transport(extra_documents={"model-card.md": CARD}) as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     "Where did the training data come from?")
    assert answer.status == "answer" and answer.text == quote
    assert len(model.requests) == 3
    assert "Remove the unsupported figures" in model.requests[-1][0][-1].content
    assert answer.citations[0].source_url == SNAPSHOT.file_url("model-card.md", line=7)
