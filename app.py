import streamlit as st

from thndr_compliance.agent import EvidenceTools, run_assessment
from thndr_compliance.chat import ChatAnswer, ChatTurn, ask
from thndr_compliance.github import GitHubError, open_github_client, parse_repository_url
from thndr_compliance.llm import GatewayError, model_client_from_env
from thndr_compliance.report import render_markdown


def _context(github, repository, *, refresh=False):
    tools = st.session_state.get("review_tools")
    if tools is not None and not refresh:
        if tools.snapshot.repository.full_name.casefold() == repository.full_name.casefold():
            tools.bind(github)
            return tools

    snapshot = github.resolve(repository)
    if tools is not None and tools.snapshot == snapshot:
        tools.bind(github)
        return tools

    tools = EvidenceTools(github, snapshot)
    st.session_state["review_tools"] = tools
    st.session_state.pop("assessment_result", None)
    st.session_state["chat_history"] = ()
    return tools


def _matches_selection(repository_url):
    tools = st.session_state.get("review_tools")
    if not tools:
        return False
    try:
        selected = parse_repository_url(repository_url)
    except ValueError:
        return False
    return tools.snapshot.repository.full_name.casefold() == selected.full_name.casefold()


def _render_assessment(result):
    snapshot = result.snapshot
    st.caption(f"{snapshot.repository.full_name} · {snapshot.default_branch} · {snapshot.commit_sha}")
    st.caption(f"Assessed {result.assessed_at.isoformat(timespec='seconds')}")
    st.download_button(
        "Download Markdown report",
        render_markdown(result),
        file_name=f"{snapshot.repository.owner}-{snapshot.repository.name}-{snapshot.commit_sha[:7]}.md",
        mime="text/markdown",
    )
    for name, criterion, finding in result.controls:
        st.subheader(name)
        st.write(criterion)
        alert = {"PASS": st.success, "FAIL": st.error, "UNKNOWN": st.warning}[finding.status]
        alert(f"{finding.status} — {finding.explanation}")
        if finding.citations:
            for number, citation in enumerate(finding.citations, 1):
                st.text(citation.quote)
                st.link_button(f"Open {name.lower()} evidence {number}", citation.source_url)
        else:
            if finding.excerpt:
                st.text(finding.excerpt)
            if finding.source_url:
                st.link_button(f"Open {name.lower()} evidence", finding.source_url)
        if finding.remediation:
            st.write(finding.remediation)


st.set_page_config(page_title="Thndr Compliance Agent", layout="wide")
st.title("Thndr Compliance Agent")
repository_url = st.text_input(
    "Public GitHub repository URL", placeholder="https://github.com/openai/whisper"
)

assessment_tab, ask_tab, activity_tab = st.tabs(["Assessment", "Ask", "Activity"])

with assessment_tab:
    if st.button("Run assessment", type="primary"):
        try:
            repository = parse_repository_url(repository_url)
            with st.spinner("Assessing repository evidence…"), open_github_client() as github:
                tools = _context(github, repository, refresh=True)
                try:
                    with model_client_from_env() as model:
                        result = run_assessment(github, tools.snapshot, model, tools=tools)
                except GatewayError:
                    result = run_assessment(github, tools.snapshot, None, tools=tools)
                st.session_state["assessment_result"] = result
        except (ValueError, GitHubError) as error:
            st.error(str(error))

    result = st.session_state.get("assessment_result")
    if result is not None and _matches_selection(repository_url):
        _render_assessment(result)

with ask_tab:
    question = st.chat_input("Ask about this repository", max_chars=2000)
    if question:
        try:
            repository = parse_repository_url(repository_url)
            with st.spinner("Checking repository evidence…"), open_github_client() as github:
                tools = _context(github, repository)
                history = st.session_state.get("chat_history", ())
                try:
                    with model_client_from_env() as model:
                        answer = ask(
                            model, tools, question,
                            report=st.session_state.get("assessment_result"), history=history,
                        )
                except GatewayError as error:
                    answer = ChatAnswer("unverified", str(error))
                st.session_state["chat_history"] = (
                    *history[-19:], ChatTurn(question, answer.text, answer.citations)
                )
        except (ValueError, GitHubError) as error:
            st.error(str(error))

    if _matches_selection(repository_url):
        for turn in st.session_state.get("chat_history", ()):
            with st.chat_message("user"):
                st.text(turn.question)
            with st.chat_message("assistant"):
                st.text(turn.answer)
                for number, citation in enumerate(turn.citations, 1):
                    st.text(citation.quote)
                    st.markdown(f"[Open source {number}]({citation.source_url})")

with activity_tab:
    if _matches_selection(repository_url):
        for event in st.session_state["review_tools"].activity:
            st.text(f"{event.origin} · {event.tool} · {event.scope} · {event.outcome}")
