import re
from html import escape
from pathlib import Path

import streamlit as st
from reportlab.platypus.doctemplate import LayoutError

from thndr_compliance.agent import EvidenceTools, run_assessment
from thndr_compliance.chat import ChatTurn, ask
from thndr_compliance.github import GitHubError, open_github_client, parse_repository_url
from thndr_compliance.llm import GatewayError, model_client_from_env
from thndr_compliance.report import COVERAGE_DESCRIPTION, citation_label, render_markdown, status_counts
from thndr_compliance.report_pdf import render_pdf


TOOL_LABELS = {
    "check_repository_facts": "Check repository facts",
    "list_candidate_documents": "List evidence files",
    "read_document": "Read document",
    "search_repository_evidence": "Search repository evidence",
    "unrecognized tool": "Unrecognized tool",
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
            st.caption(f"Assessed {result.assessed_at.isoformat(timespec='seconds')}")
        with st.container(horizontal=True, key="assessment_actions", gap="small"):
            if counts["UNKNOWN"]:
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


def _render_finding(name, criterion, finding):
    st.header(name, anchor=False)
    st.caption(criterion)
    alert = {"PASS": st.success, "FAIL": st.error, "UNKNOWN": st.warning}[finding.status]
    alert(f"{finding.status} — {finding.explanation}")
    if finding.review_note:
        st.markdown("**Agent review**")
        st.text(finding.review_note)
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
    controls = {name: (criterion, finding) for name, criterion, finding in result.controls}
    control_list, detail = st.columns([1, 2.45], gap="small")
    with control_list, st.container(border=True, key="control_list"):
        st.header("Controls", anchor=False)
        selected = st.radio(
            "Assessment controls", tuple(controls), key="assessment_control",
            label_visibility="collapsed", width="stretch",
            format_func=lambda name: f"{name} · {controls[name][1].status}",
        )
    with detail, st.container(border=True, key="finding_inspector"):
        if result.coverage is None:
            _render_finding(selected, *controls[selected])
        else:
            finding_tab, coverage_tab = st.tabs(["Finding", "Evidence coverage"])
            with finding_tab:
                _render_finding(selected, *controls[selected])
            with coverage_tab:
                _render_coverage(result.coverage)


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

        try:
            repository = parse_repository_url(repository_url)
            with open_github_client() as github:
                tools = _context(github, repository, refresh=not retry)
                try:
                    with model_client_from_env() as model:
                        result = run_assessment(github, tools.snapshot, model, tools=tools,
                                                on_stage=show_stage, on_activity=show_activity)
                except GatewayError as error:
                    result = run_assessment(github, tools.snapshot, None, tools=tools,
                                            on_stage=show_stage, on_activity=show_activity, model_error=str(error))
                st.session_state["assessment_result"] = result
            progress.update(label="Assessment completed", state="complete", expanded=False)
        except (ValueError, GitHubError) as error:
            progress.update(label="Assessment could not start", state="error", expanded=False)
            st.error(str(error))

    result = st.session_state.get("assessment_result")
    if result is not None and _matches_selection(repository_url):
        _render_assessment(result)
    else:
        with st.container(border=True):
            st.markdown("**No assessment for this repository**" if repository_url else "**Select a repository**")
            st.caption("Run an assessment to see the five controls and their evidence." if repository_url
                       else "Enter a public GitHub repository to get started.")


def _submit_question(repository_url, question, *, on_activity):
    repository = parse_repository_url(repository_url)
    with open_github_client() as github:
        tools = _context(github, repository)
        history = st.session_state.get("chat_history", ())
        activity_start = len(tools.activity)
        answer = ask(
            None, tools, question, report=st.session_state.get("assessment_result"), history=history,
            on_activity=on_activity, open_model=model_client_from_env,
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


def _answer_table(text):
    def cells(line):
        values = re.split(r"(?<!\\)\|", line.strip())
        if values[0] == "":
            values = values[1:]
        if values and values[-1] == "":
            values = values[:-1]
        return [value.strip().replace(r"\|", "|") for value in values]

    rows = [cells(line) for line in text.splitlines()]
    if len(rows) < 3:
        return None
    headers, separator, *body = rows
    if (len(headers) < 2 or len(set(headers)) != len(headers) or not all(headers)
            or any(len(row) != len(headers) for row in rows)
            or not all(re.fullmatch(r":?-{3,}:?", cell) for cell in separator)):
        return None

    columns = "".join(f'<th scope="col">{escape(header)}</th>' for header in headers)
    contents = "".join("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>" for row in body)
    return (f'<div class="th-chat-answer-table"><table><thead><tr>{columns}</tr></thead>'
            f"<tbody>{contents}</tbody></table></div>")


def _chat_answer_body(answer):
    paragraphs = answer.split("\n\n")
    tables = [_answer_table(paragraph) for paragraph in paragraphs]
    if not any(tables):
        st.text(answer)
        return
    for paragraph, table in zip(paragraphs, tables):
        if table:
            st.html(table)
        elif paragraph:
            st.text(paragraph)


def _chat_message(turn, index):
    _chat_question(turn.question, index)
    with st.chat_message("assistant", avatar=":material/chat:"):
        if turn.activity:
            panel = st.expander(f"Tool activity · {len(turn.activity)}")
            for event in turn.activity:
                _tool_activity_row(panel, event)
        _chat_answer_body(turn.answer)
        if turn.findings:
            with st.expander("Assessment findings", expanded=True):
                for finding in turn.findings:
                    st.text(f"{finding.control} · {finding.status}")
                    st.text(finding.explanation)
                    if finding.missing_paths:
                        st.text("\n".join(f"{path} — Not found" for path in finding.missing_paths))
                    if finding.source_url:
                        st.link_button(f"Open {finding.control.lower()} file", finding.source_url)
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
            except (ValueError, GitHubError) as error:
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
