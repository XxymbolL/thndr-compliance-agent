import streamlit as st

from thndr_compliance.assessment import DOCUMENTATION_CRITERION, check_readme
from thndr_compliance.github import GitHubError, open_github_client

st.set_page_config(page_title="Thndr Compliance Agent", layout="wide")
st.title("Thndr Compliance Agent")

with st.form("documentation_check"):
    repository_url = st.text_input(
        "Public GitHub repository URL",
        placeholder="https://github.com/openai/whisper",
    )
    submitted = st.form_submit_button("Check README", type="primary")

if submitted:
    st.session_state.pop("documentation_result", None)
    try:
        with open_github_client() as github:
            st.session_state["documentation_result"] = check_readme(github, repository_url)
    except (ValueError, GitHubError) as error:
        st.error(str(error))

if result := st.session_state.get("documentation_result"):
    snapshot, finding = result
    st.subheader("Documentation")
    st.caption(f"{snapshot.repository.full_name} · {snapshot.default_branch} · {snapshot.commit_sha}")
    st.write(DOCUMENTATION_CRITERION)

    alert = {"PASS": st.success, "FAIL": st.error, "UNKNOWN": st.warning}[finding.status]
    alert(f"{finding.status} — {finding.explanation}")
    if finding.excerpt:
        st.text(finding.excerpt)
    if finding.source_url:
        st.link_button("Open README at assessed commit", finding.source_url)
    if finding.remediation:
        st.write(finding.remediation)
