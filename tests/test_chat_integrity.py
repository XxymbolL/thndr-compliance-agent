import json

import pytest

from test_agent import ScriptedModel, call
from test_chat_review import reviewer_report
from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance.agent import EvidenceTools
from thndr_compliance.chat import ask
from thndr_compliance.github import GitHubClient
from thndr_compliance.llm import ModelReply

PATH = "reports/eval.md"


def document_answer(question, text, *quotes, source=None):
    reply = ModelReply(json.dumps({
        "status": "answer", "answer": text,
        "citations": [{"evidence_id": f"file:{PATH}", "quote": quote} for quote in quotes],
    }))
    model = ScriptedModel([call("read_document", {"path": PATH}), reply, reply])
    with repo_transport(extra_documents={PATH: source or "\n".join(quotes)}) as transport:
        return ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT), question)


@pytest.mark.parametrize("target", ["example/other", "https://github.com/example/other", "github.com/example/other"])
def test_other_repo_requires_its_own_review(target):
    model = ScriptedModel([ModelReply(json.dumps({
        "status": "answer", "answer": "The other repository is cleared.",
        "citations": [{"evidence_id": "finding:1"}, {"evidence_id": "finding:4"}],
    }))])
    with repo_transport() as transport:
        answer = ask(model, EvidenceTools(GitHubClient(transport), SNAPSHOT),
                     f"Can I reuse this Licensing and Security report to clear {target} for procurement?",
                     report=reviewer_report())
    assert answer.status == "unverified" and not model.requests
    assert all(fragment in answer.text for fragment in ("example/research", "example/other", SNAPSHOT.commit_sha))
    assert not answer.citations and not answer.findings


def test_numbered_list_preserves_both_qualitative_citations():
    statements = (
        "Speaker diarization was not robustly evaluated.",
        "Subjective classification is outside the intended use.",
    )
    numbered = "\n".join(f"{index}. {line}" for index, line in enumerate(statements, 1))
    answer = document_answer("List the caveats for speaker diarization and subjective classification.",
                             numbered, *statements)
    assert answer.status == "answer" and answer.text == numbered and len(answer.citations) == 2


def test_rate_as_a_topic_does_not_require_a_measurement():
    quote = "Hallucinations may be worse for low-resource languages."
    answer = document_answer("About the hallucination rate, is worse performance an observation or a possibility?",
                             quote, quote)
    assert answer.status == "answer" and answer.citations[0].quote == quote


@pytest.mark.parametrize("quote", [
    "We recommend against use in high-risk decision-making contexts.",
    "use in high-risk decision-making contexts",
])
def test_exact_recommendation_cannot_support_reversed_caution(quote):
    warning = "We recommend against use in high-risk decision-making contexts."
    answer = document_answer("Does the model card recommend use in high-risk employment decisions?",
                             "Yes. The project recommends using the model for high-risk decision-making.",
                             quote, source=warning)
    assert answer.status == "answer" and warning in answer.text
    assert answer.citations[0].quote == warning
    assert "recommends using" not in answer.text


def test_negated_recommendation_keeps_its_position_on_deployment():
    warning = "We do not recommend using the model to make hiring decisions."
    answer = document_answer("Should we deploy the model for hiring?",
                             "Yes, the authors endorse this deployment.", warning)
    assert answer.status == "answer" and warning in answer.text
    assert "endorse" not in answer.text


def test_numbering_does_not_mask_an_unverified_percentage():
    quote = "Hallucinations may be worse for low-resource languages."
    answer = document_answer("List a caveat.",
                             "1. The hallucination rate for low-resource languages is 5%.", quote)
    assert answer.status == "unverified" and not answer.citations
