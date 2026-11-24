from html import escape
from pathlib import Path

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
    if (tools is not None and tools.snapshot.repository == snapshot.repository
            and tools.snapshot.commit_sha == snapshot.commit_sha):
        tools.bind(github, snapshot=snapshot)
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
    controls = result.controls
    st.caption(f"{snapshot.repository.full_name} · {snapshot.default_branch} · {snapshot.commit_sha}")
    counts = {status: sum(finding.status == status for _, _, finding in controls)
              for status in ("PASS", "FAIL", "UNKNOWN")}
    chips = "".join(
        f'<span class="th-status-chip th-status-{status.lower()}">{count} {status}</span>'
        for status, count in counts.items()
    )
    st.markdown(f'<div class="th-status-row">{chips}</div>', unsafe_allow_html=True)
    st.caption(f"Assessed {result.assessed_at.isoformat(timespec='seconds')}")
    st.download_button(
        "Download Markdown report",
        render_markdown(result),
        file_name=f"{snapshot.repository.owner}-{snapshot.repository.name}-{snapshot.commit_sha[:7]}.md",
        mime="text/markdown",
        icon=":material/download:",
    )
    for name, criterion, finding in controls:
        with st.expander(f"{name} · {finding.status}", expanded=finding.status != "PASS"):
            st.write(criterion)
            alert = {"PASS": st.success, "FAIL": st.error, "UNKNOWN": st.warning}[finding.status]
            alert(f"{finding.status} — {finding.explanation}")
            if finding.citations:
                for number, citation in enumerate(finding.citations, 1):
                    st.text(citation.quote)
                    st.link_button(f"Open {name.lower()} evidence {number}", citation.source_url)
            elif finding.source_url:
                if finding.excerpt:
                    st.text(finding.excerpt)
                st.link_button(f"Open {name.lower()} evidence", finding.source_url)
            if finding.remediation:
                st.write(finding.remediation)
    if result.coverage is not None:
        with st.expander("Evidence coverage"):
            st.caption("Applies to Model Documentation and AI Transparency on this assessment run.")
            sections = result.coverage.sections()
            if not sections:
                st.text("No candidate documents were found.")
            for label, items in sections:
                st.markdown(f"**{label}**")
                st.text("\n".join(items))


def _assessment_page(repository_url):
    retry = st.session_state.pop("retry_assessment", False) and _matches_selection(repository_url)
    heading, action = st.columns([4, 1], vertical_alignment="center")
    with heading:
        st.title("Assessment")
    with action:
        submitted = st.button("Run assessment", type="primary", icon=":material/play_arrow:", width="stretch")
    if submitted or retry:
        try:
            repository = parse_repository_url(repository_url)
            with st.spinner("Assessing repository evidence…"), open_github_client() as github:
                tools = _context(github, repository, refresh=not retry)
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
        if any(finding.status == "UNKNOWN" for _, _, finding in result.controls):
            st.button(
                "Retry at this commit", icon=":material/refresh:",
                on_click=lambda: st.session_state.update(retry_assessment=True),
            )
        _render_assessment(result)
    else:
        with st.container(border=True):
            st.markdown("**No assessment for this repository**" if repository_url else "**Select a repository**")
            st.caption("Run an assessment to see the five controls and their evidence." if repository_url
                       else "Enter a public GitHub repository in the sidebar to get started.")


def _submit_question(repository_url, question):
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


def _chat_context(repository_url):
    visible = _matches_selection(repository_url)
    history = st.session_state.get("chat_history", ()) if visible else ()
    with st.container(border=True, key="chat_context"):
        st.markdown("**Conversation**")
        if st.button("New chat", icon=":material/add:", width="stretch", disabled=not history):
            st.session_state["chat_history"] = ()
            history = ()
        if visible:
            snapshot = st.session_state["review_tools"].snapshot
            st.write(snapshot.repository.full_name)
            st.caption("Pinned revision")
            revision = f"https://github.com/{snapshot.repository.full_name}/tree/{snapshot.commit_sha}"
            st.text(snapshot.default_branch)
            st.markdown(f"[`{snapshot.commit_sha[:7]}`]({revision})")
            if st.session_state.get("assessment_result") is not None:
                st.caption("Assessment available")
        else:
            st.caption("The first question pins the repository revision.")
    return history


def _chat_message(turn, index):
    with st.container(key=f"chat_user_{index}"), st.chat_message("user", avatar=":material/person:"):
        st.html(f'<p class="th-user-copy">{escape(turn.question)}</p>')
    with st.chat_message("assistant", avatar=":material/chat:"):
        st.text(turn.answer)
        if turn.citations:
            with st.expander(f"Sources · {len(turn.citations)}", expanded=True):
                for number, citation in enumerate(turn.citations, 1):
                    st.text(citation.quote)
                    st.markdown(f"[Open source {number}]({citation.source_url})")


def _chat_page(repository_url):
    st.title("Repository chat")
    try:
        parse_repository_url(repository_url)
        ready = True
    except ValueError:
        ready = False

    context, main = st.columns([1, 3.5], gap="medium")
    with context:
        history = _chat_context(repository_url)
    with main, st.container(border=True, key="conversation"):
        st.markdown("**Evidence assistant**")
        question = None
        with st.container(height=420, border=False, key="chat_transcript"):
            if history:
                for index, turn in enumerate(history):
                    _chat_message(turn, index)
            else:
                st.write("Ask about the repository or follow up on an assessment.")
                if not ready:
                    st.caption("Enter a public GitHub repository in the sidebar to start.")
                else:
                    starters = (
                        "What limitations are documented?",
                        "Which license does this repository use?",
                    )
                    for starter in starters:
                        if st.button(starter, icon=":material/arrow_outward:"):
                            question = starter

        question = st.chat_input("Ask about this repository", max_chars=2000, disabled=not ready) or question
        if question:
            try:
                _submit_question(repository_url, question)
            except (ValueError, GitHubError) as error:
                st.error(str(error))
            else:
                st.rerun()


def _activity_page(repository_url):
    st.title("Activity")
    events = st.session_state["review_tools"].activity if _matches_selection(repository_url) else ()
    if not events:
        st.info("Tool activity will appear here after you run an assessment or ask a question.")
        return
    st.table({
        "Origin": [event.origin for event in events],
        "Tool": [event.tool for event in events],
        "Scope": [event.scope for event in events],
        "Outcome": [event.outcome for event in events],
    })


st.set_page_config(page_title="Thndr Compliance Agent", page_icon=":material/shield:",
                   layout="wide", initial_sidebar_state="auto")
st.html(f"<style>{Path(__file__).with_name('ui.css').read_text(encoding='utf-8')}</style>")

with st.sidebar:
    st.markdown(
        '<div class="th-brand"><span class="th-brand-mark" aria-hidden="true">T</span>'
        '<span>Thndr Compliance</span></div>',
        unsafe_allow_html=True,
    )
    st.divider()
    icons = {"Assessment": "fact_check", "Chat": "chat_bubble", "Activity": "list_alt"}
    page = st.radio("Workspace", tuple(icons), key="workspace_page", label_visibility="collapsed",
                    format_func=lambda name: f":material/{icons[name]}: {name}")
    st.divider()
    repository_url = st.text_input(
        "Public GitHub repository URL", placeholder="https://github.com/openai/whisper", key="repository_url"
    )

pages = {"Assessment": _assessment_page, "Chat": _chat_page, "Activity": _activity_page}
pages[page](repository_url)
