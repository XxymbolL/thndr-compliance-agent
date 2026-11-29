from html import escape
from pathlib import Path

import streamlit as st
from streamlit.logger import get_logger
from reportlab.platypus.doctemplate import LayoutError

from thndr_compliance.agent import run_assessment
from thndr_compliance.assessment import ControlResult
from thndr_compliance.chat import ChatTurn, ask
from thndr_compliance.evidence_tools import EvidenceTools
from thndr_compliance.github import GitHubError, open_github_client, parse_repository_url
from thndr_compliance.runtime import (
    DEFAULT_ASSESSMENT_TIMEOUT_SECONDS, GatewayError, agent_runtime_from_env, turn_budget,
)
from thndr_compliance.timing import AssessmentPaused, TurnBudget
from thndr_compliance.report import COVERAGE_DESCRIPTION, STATUS_DEFINITIONS, citation_label, render_markdown, status_counts
from thndr_compliance.report_pdf import render_pdf


get_logger("thndr_compliance")

TOOL_LABELS = {
    "check_repository_facts": "Check repository facts",
    "list_repository_files": "Search the repository file tree",
    "list_candidate_documents": "List evidence files",
    "read_document": "Read document",
    "search_repository_evidence": "Search repository evidence",
    "find_source_files": "Find source files",
    "read_source": "Read source lines",
}
OUTCOME_LABELS = {
    "ok": "Completed",
    "cached": "Cached",
    "incomplete": "Incomplete",
    "unavailable": "Unavailable",
    "rejected": "Rejected",
}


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
    st.session_state.pop("assessment_pdf", None)
    st.session_state.pop("assessment_control", None)
    st.session_state.pop("assessment_paused", None)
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


def _assessment_pdf(result):
    cached = st.session_state.get("assessment_pdf")
    if cached is None or cached[0] is not result:
        try:
            pdf = render_pdf(result)
        except (LayoutError, ValueError):
            pdf = None
        cached = (result, pdf)
        st.session_state["assessment_pdf"] = cached
    return cached[1]


def _assessment_overview(result):
    snapshot = result.snapshot
    name = f"{snapshot.repository.owner}-{snapshot.repository.name}-{snapshot.commit_sha[:7]}"
    counts = status_counts(result)
    chips = "".join(
        f'<span class="th-status-chip th-status-{status.lower()}">{count} {status}</span>'
        for status, count in counts.items()
    )
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                      key="assessment_overview"):
        with st.container(key="assessment_totals", gap=None):
            st.html(f'<div class="th-status-row">{chips}</div>')
            st.caption(f"Assessed {result.assessed_at.isoformat(timespec='seconds')}",
                       help="\n\n".join(f"**{status}** means {definition}"
                                        for status, definition in STATUS_DEFINITIONS.items()))
        with st.container(horizontal=True, key="assessment_actions", gap="small"):
            if counts["UNKNOWN"] and not st.session_state.get("assessment_paused"):
                st.button(
                    "Retry at this commit", icon=":material/refresh:",
                    on_click=lambda: st.session_state.update(retry_assessment=True),
                )
            st.download_button(
                "Download Markdown report",
                render_markdown(result),
                file_name=f"{name}.md",
                mime="text/markdown",
                icon=":material/download:",
                on_click="ignore",
            )
            pdf = _assessment_pdf(result)
            if pdf is None:
                st.caption("PDF could not be generated for this assessment.")
            else:
                st.download_button("Download PDF", pdf, file_name=f"{name}.pdf", mime="application/pdf",
                                   icon=":material/download:", on_click="ignore")


def _render_finding(control: ControlResult):
    name, finding = control.name, control.finding
    st.header(name, anchor=False)
    st.caption(control.criterion)
    alert = {"PASS": st.success, "FAIL": st.error, "UNKNOWN": st.warning}[finding.status]
    alert(f"{finding.status} — {finding.explanation}")
    if finding.missing_paths:
        st.markdown("**Paths checked at the assessed commit**")
        st.text("\n".join(f"{path} — Not found" for path in finding.missing_paths))
    if finding.citations:
        for number, citation in enumerate(finding.citations, 1):
            if citation.kind:
                st.caption(citation_label(citation, number))
            st.text(citation.quote)
            st.link_button(f"Open {name.lower()} evidence {number}", citation.source_url)
    elif finding.source_url:
        if finding.excerpt:
            st.text(finding.excerpt)
        st.link_button(f"Open {name.lower()} evidence", finding.source_url)
    if finding.remediation:
        st.markdown("**Remediation**")
        st.write(finding.remediation)
    if finding.retest:
        st.markdown("**Retest**")
        st.write(finding.retest)


def _render_coverage(coverage):
    st.caption(COVERAGE_DESCRIPTION)
    sections = coverage.sections()
    if not sections:
        st.text("No candidate documents were found.")
    for label, items in sections:
        st.markdown(f"**{label}**")
        st.text("\n".join(items))


def _render_assessment(result):
    _assessment_overview(result)
    controls = {control.name: control for control in result.controls}
    control_list, detail = st.columns([1, 2.45], gap="small")
    with control_list, st.container(border=True, key="control_list"):
        st.header("Controls", anchor=False)
        selected = st.radio(
            "Assessment controls", tuple(controls), key="assessment_control",
            label_visibility="collapsed", width="stretch",
            format_func=lambda name: f"{name} · {controls[name].finding.status}",
        )
    with detail, st.container(border=True, key="finding_inspector"):
        control = controls[selected]
        coverage = control.finding.coverage
        if coverage is None:
            _render_finding(control)
        else:
            finding_tab, coverage_tab = st.tabs(["Finding", "Evidence coverage"])
            with finding_tab:
                _render_finding(control)
            with coverage_tab:
                _render_coverage(coverage)


def _assessment_page(repository_url):
    retry = st.session_state.pop("retry_assessment", False) and _matches_selection(repository_url)
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                      key="page_heading"):
        st.title("Assessment", anchor=False, width="content")
        submitted = st.button("Run assessment", type="primary", icon=":material/play_arrow:")
    if submitted or retry:
        progress = st.status("Retrying assessed commit…" if retry else "Resolving repository commit…", expanded=True)

        def show_stage(stage):
            progress.update(label=stage, expanded=True)

        def show_activity(event):
            _tool_activity_row(progress, event)

        config_error = None
        try:
            turn = turn_budget("assessment")
        except GatewayError as error:
            turn = TurnBudget("assessment", DEFAULT_ASSESSMENT_TIMEOUT_SECONDS)
            config_error = str(error)

        try:
            repository = parse_repository_url(repository_url)
            if not retry:
                st.session_state.pop("assessment_paused", None)
            with open_github_client() as github:
                with turn.measure("retrieval"):
                    tools = _context(github, repository, refresh=not retry)
                result = run_assessment(
                    github, tools.snapshot, tools=tools, open_model=agent_runtime_from_env,
                    on_stage=show_stage, on_activity=show_activity, model_error=config_error, turn=turn, resume=retry,
                )
                st.session_state["assessment_result"] = result
                st.session_state.pop("assessment_paused", None)
            progress.update(label="Assessment completed", state="complete", expanded=False)
        except AssessmentPaused:
            st.session_state["assessment_paused"] = True
            progress.update(label="Assessment paused", state="complete", expanded=False)
        except (ValueError, GitHubError) as error:
            turn.record(repository.full_name if isinstance(error, GitHubError) else "invalid", None,
                        {"assessment": "resolution"})
            progress.update(label="Assessment could not start", state="error", expanded=False)
            st.error(str(error))

    paused = st.session_state.get("assessment_paused") and _matches_selection(repository_url)
    if paused:
        st.info("The assessment reached its time limit. Retry to continue at the pinned commit.")
        st.button("Retry at this commit", icon=":material/refresh:", key="resume_paused_assessment",
                  on_click=lambda: st.session_state.update(retry_assessment=True))
    result = st.session_state.get("assessment_result")
    if result is not None and _matches_selection(repository_url):
        _render_assessment(result)
    elif not paused:
        with st.container(border=True):
            st.markdown("**No assessment for this repository**" if repository_url else "**Select a repository**")
            st.caption("Run an assessment to see the five controls and their evidence." if repository_url
                       else "Enter a public GitHub repository to get started.")


def _submit_question(repository_url, question, *, on_activity):
    turn = turn_budget("chat")
    repository = parse_repository_url(repository_url)
    with open_github_client() as github:
        try:
            with turn.measure("retrieval"):
                tools = _context(github, repository)
        except GitHubError:
            turn.record(repository.full_name, None, {"answer": "resolution"})
            raise
        history = st.session_state.get("chat_history", ())
        activity_start = len(tools.activity)
        answer = ask(
            None, tools, question, report=st.session_state.get("assessment_result"), history=history,
            on_activity=on_activity, open_model=agent_runtime_from_env, turn=turn,
        )
        activity = tuple(tools.activity[activity_start:])
        turn = ChatTurn(question, answer.text, answer.citations, activity, answer.findings)
        st.session_state["chat_history"] = (*history[-19:], turn)


def _chat_context(repository_url):
    visible = _matches_selection(repository_url)
    history = st.session_state.get("chat_history", ()) if visible else ()
    with st.container(border=True, key="chat_context"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                          gap=None, key="chat_outline_header"):
            st.header("Questions", anchor=False, width="content")
            if st.button("New chat", icon=":material/add:", disabled=not history):
                st.session_state["chat_history"] = ()
                history = ()
        with st.container(height=480, border=False, key="chat_outline"):
            if history:
                links = "".join(
                    f'<li><a href="#question-{index}">{escape(turn.question)}</a></li>'
                    for index, turn in enumerate(history)
                )
                st.html(f'<nav aria-label="Questions in this chat"><ol>{links}</ol></nav>')
            else:
                st.caption("No questions yet.")
    return history


def _chat_question(question, index):
    with st.container(key=f"chat_user_{index}"), st.chat_message("user", avatar=":material/person:"):
        st.html(f'<p id="question-{index}" tabindex="-1" class="th-user-copy">{escape(question)}</p>')


def _tool_activity_row(container, event):
    action = TOOL_LABELS.get(event.tool, "Unrecognized tool")
    outcome = OUTCOME_LABELS.get(event.outcome, "Unknown")
    container.html(
        '<div class="th-tool-event">'
        f'<strong>{action}</strong>'
        f'<span class="th-tool-scope">{escape(event.scope)}</span>'
        f'<span class="th-tool-outcome">{outcome}</span>'
        '</div>'
    )


def _chat_message(turn, index):
    _chat_question(turn.question, index)
    with st.chat_message("assistant", avatar=":material/chat:"):
        if turn.activity:
            panel = st.expander(f"Tool activity · {len(turn.activity)}")
            for event in turn.activity:
                _tool_activity_row(panel, event)
        if turn.answer:
            st.text(turn.answer)
        if turn.findings:
            with st.expander("Assessment findings", expanded=not turn.answer):
                for finding in turn.findings:
                    st.text(f"{finding.control} · {finding.status}")
                    st.text(finding.explanation)
                    if finding.missing_paths:
                        st.text("\n".join(f"{path} — Not found" for path in finding.missing_paths))
                    if finding.source_url:
                        st.link_button(f"Open {finding.control.lower()} evidence", finding.source_url)
                    if finding.remediation:
                        st.text(f"Next step: {finding.remediation}")
                    if finding.retest:
                        st.text(f"Retest: {finding.retest}")
        if turn.citations:
            with st.expander(f"Sources · {len(turn.citations)}", expanded=True):
                for number, citation in enumerate(turn.citations, 1):
                    st.text(citation.quote)
                    st.markdown(f"[Open source {number}]({citation.source_url})")


def _chat_page(repository_url):
    with st.container(key="page_heading"):
        st.title("Repository chat", anchor=False)
    try:
        parse_repository_url(repository_url)
        ready = True
    except ValueError:
        ready = False

    context, main = st.columns([1, 2.45], gap="small")
    with context:
        history = _chat_context(repository_url)
    with main, st.container(border=True, key="conversation"):
        st.header("Conversation", anchor=False)
        question = None
        with st.container(height=420, border=False, key="chat_transcript"):
            for index, turn in enumerate(history):
                _chat_message(turn, index)
            if not history:
                intro = st.empty()
                with intro.container():
                    st.caption("Ask about repository evidence or follow up on an assessment.")
                    if not ready:
                        st.write("Enter a public GitHub repository to start.")
                    else:
                        starters = (
                            "What limitations are documented?",
                            "Which license does this repository use?",
                        )
                        for starter in starters:
                            if st.button(starter, icon=":material/arrow_outward:"):
                                question = starter
            pending = st.empty()

        question = st.chat_input("Ask about this repository", max_chars=2000, disabled=not ready) or question
        if question:
            if not history:
                intro.empty()
            with pending.container():
                _chat_question(question, len(history))
                with st.chat_message("assistant", avatar=":material/chat:"):
                    progress = st.status("Checking repository evidence…", expanded=True)
            try:
                _submit_question(repository_url, question, on_activity=lambda event: _tool_activity_row(progress, event))
            except (ValueError, GitHubError, GatewayError) as error:
                pending.empty()
                st.error(str(error))
            else:
                st.rerun()


def _activity_page(repository_url):
    with st.container(key="page_heading"):
        st.title("Activity", anchor=False)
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
                    width="stretch", format_func=lambda name: f":material/{icons[name]}: {name}")

with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom",
                  key="workspace_toolbar"):
    repository_url = st.text_input(
        "Public GitHub repository URL", placeholder="https://github.com/openai/whisper",
        key="repository_url", width=430,
    )
    revision_details = st.empty()

pages = {"Assessment": _assessment_page, "Chat": _chat_page, "Activity": _activity_page}
pages[page](repository_url)
if _matches_selection(repository_url):
    snapshot = st.session_state["review_tools"].snapshot
    revision = f"https://github.com/{snapshot.repository.full_name}/tree/{snapshot.commit_sha}"
    revision_details.caption(
        f"Pinned commit · {snapshot.default_branch} · [`{snapshot.commit_sha}`]({revision})"
    )
