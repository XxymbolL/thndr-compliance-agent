from contextlib import contextmanager
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from test_agent import ScriptedModel, call
from test_evidence import SNAPSHOT, repo_transport
from thndr_compliance.github import GitHubClient
from thndr_compliance.llm import ModelReply


def test_chat_renders_the_answer_table_and_retains_pinned_sources(monkeypatch):
    quote = "# Interview Transcriber"
    table = (
        "| Item | Finding | Evidence |\n"
        "| --- | --- | --- |\n"
        "| README | Interview Transcriber | Source 1 |\n"
        "| Notes | ![untrusted](https://example.net/image.png) | Value \\| qualifier |"
    )

    @contextmanager
    def github():
        with repo_transport(extra_documents={"README.md": quote}) as transport:
            client = GitHubClient(transport)
            monkeypatch.setattr(client, "resolve", lambda repository: SNAPSHOT)
            yield client

    @contextmanager
    def model():
        yield ScriptedModel([
            call("read_document", {"path": "README.md"}),
            ModelReply(json.dumps({"status": "answer", "answer": table, "citations": [
                {"evidence_id": "file:README.md", "quote": quote},
            ]})),
        ])

    monkeypatch.setattr("thndr_compliance.github.open_github_client", github)
    monkeypatch.setattr("thndr_compliance.llm.model_client_from_env", model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15).run()
    app.text_input(key="repository_url").set_value("https://github.com/example/research").run()
    app.radio(key="workspace_page").set_value("Chat").run()
    app.chat_input[0].set_value("Render an evidence table for the README.").run()
    assert not app.exception
    turn = app.session_state["chat_history"][-1]
    assert turn.answer == table and turn.citations[0].source_url == SNAPSHOT.file_url("README.md", line=1)
    [table_html] = [item.proto.body for item in app.get("html") if "<table>" in item.proto.body]
    assert 'scope="col">Evidence</th>' in table_html
    assert "<td>Interview Transcriber</td>" in table_html and "<td>Value | qualifier</td>" in table_html
    assert "<a " not in table_html and "<img " not in table_html
    assert all(item.value != table for item in app.text)
