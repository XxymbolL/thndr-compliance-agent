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
4. Verify cited excerpts against the returned text and generate commit-pinned links. A finding of absence requires a successful, complete inventory and full review of the relevant documents.
5. Send one tool-free request to the configured model to check whether each cited passage supports its criterion. Python publishes the final status. Failed reads, incomplete review, and unsupported or unavailable verification yield `UNKNOWN` for affected controls.

## Design decisions

- **One tool loop for assessment and chat.** Both flows use the same repository-bound tools with limits on calls and evidence size. Chat can cite a saved finding or retrieve more evidence. It checks drafted claims in one tool-free batch and displays verified parts alongside canonical findings and source quotes. Later turns can retry reads that failed at the same commit.
- **Search and coverage serve different purposes.** BM25 helps the model find relevant passages. The evidence catalog also records which documents were read, skipped, or unavailable, so the assessment can distinguish confirmed gaps from incomplete review.
- **Repository content is untrusted evidence.** Tool arguments are validated in Python. Tools read supported paths for the active commit through GitHub REST. The app verifies source IDs and quotes. The cross-check receives those quotes and their source context through a fresh request to the same model.
- **One result for all report formats.** The UI, Markdown, and PDF render the same assessment record, including its revision, statuses, explanations, citations, and next steps.
- **Provider adapters keep protocol details out of the workflow.** Both Chat Completions and Anthropic Messages use the same Python interface for requests and tool results. Session memory keeps the app self-contained for local review.
