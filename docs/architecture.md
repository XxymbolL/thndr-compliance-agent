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
4. Verify cited excerpts against the returned text and generate commit-pinned links. A finding of absence requires complete review of the relevant documents. Failed reads, incomplete review, and unsupported judgments produce `UNKNOWN` when the available evidence cannot establish a decision.

## Design decisions

- **One tool loop for assessment and chat.** Both flows use the same repository-bound tools with limits on calls and evidence size. Chat can cite a saved finding or retrieve more evidence. The UI renders saved findings from the report and shows quotes separately.
- **Search and coverage serve different purposes.** BM25 helps the model find relevant passages. The evidence catalog also records which documents were read, skipped, or unavailable, so the assessment can distinguish confirmed gaps from incomplete review.
- **Repository content is untrusted evidence.** Tool arguments are validated in Python. Tools read supported paths for the active commit through GitHub REST. The app verifies source IDs and quotes. The model interprets what the evidence means.
- **One result for all report formats.** The UI, Markdown, and PDF render the same assessment record, including its revision, statuses, explanations, citations, and next steps.
- **Provider adapters keep protocol details out of the workflow.** Both Chat Completions and Anthropic Messages use the same Python interface for requests and tool results. Session memory keeps the app self-contained for local review.
