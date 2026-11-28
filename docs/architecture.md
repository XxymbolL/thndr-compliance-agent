# Architecture

The Python backend and Streamlit UI run in one process. A session keeps the selected repository, its pinned commit, retrieved evidence, chat history, and the latest report.

```mermaid
flowchart LR
    Reviewer --> UI["Streamlit"]
    UI --> Workflow["Assessment and chat"]
    Workflow --> Tools["Read-only evidence tools"]
    Tools --> GitHub["GitHub REST"]
    Workflow --> Model["Configured LLM adapter"]
    Workflow --> Result["Validated assessment"]
    Result --> View["UI · Markdown · PDF"]
```

## How an assessment works

1. Resolve the public repository and its default branch commit. Read all evidence at that revision.
2. Evaluate Documentation, Licensing, and Security in Python. These checks can publish results while the model API is unavailable.
3. Give the model read-only tools to list candidate documents, search relevant passages, and read files. The model selects evidence and proposes judgments for Model Documentation and AI Transparency.
4. Resolve the selected source IDs and line ranges against the text shown to the model. For a long source line, the model can select a numbered excerpt within that line. Python extracts the verbatim quote and makes the commit-pinned link. A finding of absence requires a successful, complete inventory and full review of the relevant documents.
5. Cross-check each document decision in one tool-free request. The verifier checks that the intended use and limitation describe the same model. For a proposed absence, it sees the fully reviewed documents. Python publishes `UNKNOWN` when the decision cannot be confirmed.

## Design decisions

- **Bounded retrieval and synthesis.** Assessment and chat share the evidence tool loop. Two batches without new evidence or review progress stop retrieval early. The final drafting slot is tool-free and receives the numbered sources already shared. If only a couple of assessment candidates remain, the app can read them within the remaining retrieval limits before synthesis.
- **One elapsed-time budget.** The clock starts before commit resolution and covers GitHub requests, provider calls, retries, and verification. Both provider adapters use cancellable HTTP requests. A timed-out GitHub read gets one retry when retrieval time remains. A chat turn preserves verified parts and relevant saved findings if optional repair expires. Unanswered topics keep their wording from the question.
- **Coverage and scope.** BM25 searches document evidence, while the catalog tracks which files were fully reviewed. Chat starts with matching excerpts from documents already cached at the active commit. The detected license file is also available in chat. Its terms can establish what the text permits or restricts. The Licensing control uses GitHub’s SPDX result and the rubric’s allowlist.
- **Independent verification.** The verifier receives source excerpts and surrounding context. Measurements include headings, table labels, and nearby notes or footnotes. For a cached license question, the draft sees quote candidates and saved findings first. The app verifies selected quotes and new claims together in the remaining verification window. Cached quotes and relevant saved findings can skip an optional repair when they cover the requested parts. An uncovered request can still use the remaining synthesis window. Chat verifies a requested qualitative fallback from shared evidence before optional synthesis. The answer retains verified citations if synthesis expires. A saved finding answers its own formal status question. Separate factual requests still need verified evidence. The UI, Markdown, and PDF use the same assessment result.
- **Local timings.** The server log records per-turn retrieval, drafting, synthesis, and verification seconds, plus individual model call durations, expired phases, tool count, and answer coverage. Each entry includes the repository and pinned commit.

## Live acceptance after a provider change

Start each replay in a fresh Streamlit session. For cold chat, ask the question before assessment so the evidence cache is empty. For warm chat, run the assessment first. Record the resolved default-branch SHA shown in the app. Compare replays only when their SHAs match. For a same-session check with an incomplete assessment, use **Retry at this commit** to reuse the pinned SHA. For chat, use **New chat** to clear its history and keep the pinned SHA. Use the server logs or elapsed UI time to record the median and longest observed time per scenario. Count complete and partial answers separately. Count phase expirations even when a turn returns usable evidence.

| Repository | Assessment and chat checks |
| --- | --- |
| Whisper | Five controls agree across formats. Ask what 65% measures and confirm no Security panel appears. Ask what exact percentage of Spanish-language transcriptions contain hallucinations and request a general limitation as a fallback. The reply should name the unverified percentage and cite the limitation at its documented scope. |
| Stable Diffusion | Model Documentation cites the linked description verbatim. After assessment, ask for the redistribution terms and whether the repository meets the approved SPDX list. Check for operative clauses in the pinned license file and the saved Licensing finding. Licensing stays `UNKNOWN` when GitHub reports `NOASSERTION`. |
| tiktoken | Review both candidate documents. Each document control should reach a supported decision or give a specific reason for `UNKNOWN`. An older-tag question should identify the active commit. |

For each assessment, compare the statuses, evidence, and commit-pinned source links in the UI, Markdown, and PDF.
