import streamlit as st

from thndr_compliance.agent import run_assessment
from thndr_compliance.github import GitHubError, open_github_client, parse_repository_url
from thndr_compliance.llm import GatewayError, model_client_from_env
from thndr_compliance.report import render_markdown

st.set_page_config(page_title="Thndr Compliance Agent", layout="wide")
st.title("Thndr Compliance Agent")

with st.form("repository_assessment"):
    repository_url = st.text_input(
        "Public GitHub repository URL",
        placeholder="https://github.com/openai/whisper",
    )
    submitted = st.form_submit_button("Run assessment", type="primary")

if submitted:
    st.session_state.pop("assessment_result", None)
    try:
        with open_github_client() as github:
            snapshot = github.resolve(parse_repository_url(repository_url))
            with st.spinner("Assessing repository evidence…"):
                try:
                    with model_client_from_env() as model:
                        result = run_assessment(github, snapshot, model)
                except GatewayError:
                    result = run_assessment(github, snapshot, None)
            st.session_state["assessment_result"] = result
    except (ValueError, GitHubError) as error:
        st.error(str(error))

if result := st.session_state.get("assessment_result"):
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
    with st.expander("Activity"):
        for event in result.activity:
            st.text(f"{event.origin} · {event.tool} · {event.scope} · {event.outcome}")
