# Architecture

Streamlit and the Python backend run in one process. Each session holds the selected repository
and commit, cached evidence, chat history, and the latest assessment.

```mermaid
flowchart LR
    UI["Streamlit"] --> Review["Assessment and chat"]
    Review --> Agent["Pydantic AI"]
    Agent --> Tools["Read-only evidence tools"]
    Tools --> GitHub["GitHub REST · pinned commit"]
    Agent --> Verification["Citation checks and evidence review"]
    Verification --> UI
    Verification --> Report["Markdown and PDF"]
```

## Assessment and chat

1. Resolve a public repository's default branch to a commit. GitHub requests and source links use
   that revision. An explicit retry uses the same commit and can reuse previously retrieved evidence.
2. Check the README, license allowlist, and nonempty `SECURITY.md` in Python. Failed retrievals
   yield `UNKNOWN`. Pydantic AI gathers evidence and returns typed proposals for Model
   Documentation and AI Transparency.
3. Resolve each proposed citation against lines shown to the model. A second, tool-free model
   request checks that the evidence supports the decision. A document-based `FAIL` requires a
   complete inventory and full review of the candidate documents.
4. For chat, use the same evidence tools and include any saved findings from the active commit.
   The agent can find source and configuration paths and read numbered ranges from up to four
   files per turn. One batch checks each claim and identifies unanswered parts. Verified claims
   and gaps can appear in the same answer.

## Limits and trade-offs

- Pydantic AI supplies provider integration, typed outputs, and bounded tool calling. Python
  generates citation URLs, enforces repository scope, and interprets the rubric. Repository files
  and conversation history are treated as untrusted evidence.
- Path matching keeps source retrieval bounded. Document search ranks candidate paths before
  fetching them, then uses BM25 to rank passages. The catalog tracks documents read in full
  and reports omissions, unreadable files, and discovery limits.
- One elapsed-time budget covers GitHub resolution, drafting, optional tool-free recovery, and
  verification. Before assessment recovery, Python can read one discovered model card or the last
  candidate within the existing evidence limits. Recovery uses a shorter prompt. Recovery and
  verification have an 8,192-token output cap. Truncation, phase timings, expiry, and activity counts
  are logged locally.
- The UI, Markdown, and PDF render the same assessment. The report checks repository evidence
  against the assignment's five controls.

## Demo replay

Run a Whisper assessment, check both downloads, and ask a cited model-card or source-code
question in Chat. For a second repository, try `https://github.com/openai/tiktoken`. Record the
commit shown in the UI so you can compare findings with the cited files.
