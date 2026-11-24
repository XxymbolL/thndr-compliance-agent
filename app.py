import streamlit as st

from thndr_compliance.assessment import check_objective_controls
from thndr_compliance.github import GitHubError, open_github_client, parse_repository_url

st.set_page_config(page_title="Thndr Compliance Agent", layout="wide")
st.title("Thndr Compliance Agent")

with st.form("documentation_check"):
    repository_url = st.text_input(
        "Public GitHub repository URL",
        placeholder="https://github.com/openai/whisper",
    )
    submitted = st.form_submit_button("Check repository controls", type="primary")

if submitted:
    st.session_state.pop("objective_results", None)
    try:
        with open_github_client() as github:
            snapshot = github.resolve(parse_repository_url(repository_url))
            st.session_state["objective_results"] = snapshot, check_objective_controls(github, snapshot)
    except (ValueError, GitHubError) as error:
        st.error(str(error))

if result := st.session_state.get("objective_results"):
    snapshot, controls = result
    st.caption(f"{snapshot.repository.full_name} · {snapshot.default_branch} · {snapshot.commit_sha}")
    for name, criterion, finding in controls:
        st.subheader(name)
        st.write(criterion)
        alert = {"PASS": st.success, "FAIL": st.error, "UNKNOWN": st.warning}[finding.status]
        alert(f"{finding.status} — {finding.explanation}")
        if finding.excerpt:
            st.text(finding.excerpt)
        if finding.source_url:
            st.link_button(f"Open {name.lower()} evidence", finding.source_url)
        if finding.remediation:
            st.write(finding.remediation)
