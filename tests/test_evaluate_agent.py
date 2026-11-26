import json
from contextlib import contextmanager

import pytest

from scripts import evaluate_agent
from test_agent import ScriptedModel, call
from thndr_compliance.assessment import Citation
from thndr_compliance.github import Repository, RepositorySnapshot
from thndr_compliance.llm import GatewayError, ModelReply


def test_citation_scoring_requires_the_labeled_lines_and_pinned_commit():
    snapshot = RepositorySnapshot(Repository("example", "eval"), "main", "a" * 40)
    documents = {"model-card.md": "# Model Card\nFor interview transcription.\nErrors increase with overlapping speech."}
    url = snapshot.file_url("model-card.md", line=2)
    quote = "For interview transcription.\nErrors increase with overlapping speech."
    labels = ["model-card.md#L2", "model-card.md#L3"]

    assert evaluate_agent._citation_status(snapshot, documents, (Citation(f"{url}-L3", quote),), labels) == "valid"
    assert evaluate_agent._citation_status(snapshot, documents, (Citation(url, "For interview transcription."),), labels) == "missing labeled evidence"
    assert evaluate_agent._citation_status(snapshot, documents, (Citation(url, quote),), labels) == "invalid permalink or quote"
    wrong_commit = url.replace(snapshot.commit_sha, "b" * 40) + "-L3"
    assert evaluate_agent._citation_status(snapshot, documents, (Citation(wrong_commit, quote),), labels) == "invalid permalink or quote"


def test_cli_scores_the_eight_cases_through_the_production_agent(monkeypatch, capsys):
    def cite(kind, path, quote):
        return {"kind": kind, "evidence_id": f"file:{path}", "quote": quote}

    def assessment(card, transparency):
        return ModelReply(json.dumps({"model_documentation": card, "ai_transparency": transparency}))

    def judgment(status, *citations):
        return {"status": status, "explanation": "Fixture verdict.", "citations": citations}

    facts = call("check_repository_facts")
    readme = call("read_document", {"path": "README.md"})
    card = call("read_document", {"path": "model-card.md"})
    failure = judgment("FAIL")
    limitation = "Accuracy drops when multiple speakers overlap."
    model = ScriptedModel([
        facts, card, assessment(
            judgment("PASS", cite("model_card", "model-card.md", "An encoder-decoder speech recognition model.")),
            judgment("PASS", cite("intended_use", "model-card.md", "For offline transcription of interview recordings."),
                     cite("limitation", "model-card.md", limitation)),
        ),
        facts, readme, assessment(
            judgment("PASS", cite("model_card", "README.md", "A character-level model that recognizes speech.")),
            failure,
        ),
        facts, readme, assessment(failure, failure),
        facts, readme, card, assessment(failure, failure),
        facts, readme, card, assessment(
            judgment("PASS", cite("model_card", "model-card.md", "An encoder-decoder speech recognition model.")),
            failure,
        ),
        facts, card, readme, assessment(
            judgment("UNKNOWN"),
            judgment("PASS", cite("intended_use", "README.md", "For offline transcription of interview recordings."),
                     cite("limitation", "README.md", limitation)),
        ),
        card, ModelReply(json.dumps({
            "status": "answer", "answer": "Accuracy drops when speakers overlap.",
            "citations": [{"evidence_id": "file:model-card.md", "quote": limitation}],
        })),
        ModelReply('{"status":"out_of_scope"}'),
    ])

    @contextmanager
    def configured_model():
        yield model

    monkeypatch.setattr(evaluate_agent, "model_client_from_env", configured_model)
    assert evaluate_agent.main() == 0
    output = capsys.readouterr().out
    assert "8 passed | 0 mismatched | 0 gateway-blocked | 0 skipped" in output
    assert "expected UNKNOWN, got UNKNOWN | citations: none | coverage: blocked file recorded" in output
    assert "expected answer, got answer | citations: valid" in output


def test_cli_fails_when_model_judgments_do_not_match_labels(monkeypatch, capsys):
    @contextmanager
    def configured_model():
        facts_and_no_decision = [call("check_repository_facts"), ModelReply("{}")]
        yield ScriptedModel([*facts_and_no_decision * 6, *[ModelReply("{}")] * 4])

    monkeypatch.setattr(evaluate_agent, "model_client_from_env", configured_model)
    assert evaluate_agent.main() == 1
    output = capsys.readouterr().out
    assert "expected PASS, got UNKNOWN | citations: missing labeled evidence" in output
    assert "0 passed | 8 mismatched | 0 gateway-blocked | 0 skipped" in output


@pytest.mark.parametrize("during_request", [False, True])
def test_cli_exits_with_failure_when_gateway_is_unavailable(monkeypatch, capsys, during_request):
    @contextmanager
    def unavailable_model():
        error = GatewayError("Gateway unavailable.")
        if not during_request:
            raise error
        yield ScriptedModel([error])

    monkeypatch.setattr(evaluate_agent, "model_client_from_env", unavailable_model)
    assert evaluate_agent.main() == 1
    output = capsys.readouterr()
    assert "Gateway unavailable." in output.err
    expected = ("0 passed | 0 mismatched | 1 gateway-blocked | 7 skipped" if during_request else
                "0 passed | 0 mismatched | 0 gateway-blocked | 8 skipped")
    assert expected in output.out


def test_eval_rejects_a_transparency_pass_supported_by_an_irrelevant_authentic_quote(capsys):
    cases = json.loads(evaluate_agent.FIXTURE.read_text())["assessments"]
    case = next(case for case in cases if case["name"] == "irrelevant-authentic-limitation")

    def cite(kind, quote):
        return {"kind": kind, "evidence_id": "file:model-card.md", "quote": quote}

    model = ScriptedModel([
        call("check_repository_facts"),
        call("read_document", {"path": "README.md"}),
        call("read_document", {"path": "model-card.md"}),
        ModelReply(json.dumps({
            "model_documentation": {
                "status": "PASS", "explanation": "The card describes the model.",
                "citations": [cite("model_card", "An encoder-decoder speech recognition model.")],
            },
            "ai_transparency": {
                "status": "PASS", "explanation": "Both claims are documented.",
                "citations": [
                    cite("intended_use", "For offline transcription of interview recordings."),
                    cite("limitation", "The benchmark viewer rounds scores to two decimal places."),
                ],
            },
        })),
    ])

    assert not evaluate_agent._evaluate_case(case, case, model)
    assert "MISMATCH AI Transparency | expected FAIL, got PASS | citations: valid" in capsys.readouterr().out
