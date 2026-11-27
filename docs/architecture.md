# Thndr Compliance Agent architecture

This document describes the V1 design. The assessment evaluates five repository controls, and the chat answers questions from the same repository evidence. The reference assessment uses `openai/whisper`.

## C4 system context

```mermaid
flowchart LR
    Reviewer["Reviewer"]
    Agent["Thndr Compliance Agent<br/>Software system"]
    GitHub["GitHub<br/>Repository metadata and documents"]
    Model["Configured LLM endpoint<br/>Chat Completions or Anthropic Messages"]

    Reviewer -->|"Submits a public repo URL and asks questions"| Agent
    Agent -->|"Shows findings, citations, and tool activity"| Reviewer
    Agent -->|"Reads public repository evidence"| GitHub
    Agent -->|"Sends the rubric, tool definitions, and evidence"| Model
```

## C4 container

```mermaid
flowchart LR
    Browser["Reviewer browser"]
    GitHub["GitHub REST API<br/>External software system"]
    Model["LLM API<br/>External software system"]

    subgraph Thndr["Thndr Compliance Agent"]
        App["Streamlit application<br/>Python web application<br/>Hosts workflow, tools, rubric, and report rendering"]
    end

    Browser -->|"Submits requests over HTTP"| App
    App -->|"Shows results and exports Markdown"| Browser
    App -->|"Reads repository snapshots over HTTPS"| GitHub
    App -->|"Sends model requests through the configured adapter"| Model
```

The UI and backend run in the same local application. The workflow owns the session context, which holds the active repository and commit, evidence, search index, chat history, report, and activity. Changing repository or commit starts a fresh context. The reviewer can retain an assessment by downloading its Markdown report.

## Run assessment

```mermaid
sequenceDiagram
    actor R as Reviewer
    participant UI as Streamlit
    participant W as Assessment workflow
    participant T as Evidence tools
    participant G as GitHub REST API
    participant M as LLM adapter
    participant P as Rubric

    R->>UI: Run assessment with repository URL
    UI->>W: Start assessment
    W->>G: Resolve public repo and default branch commit
    G-->>W: Repository and commit SHA
    W->>T: Check objective controls
    T->>G: Read README, license, and security evidence
    T-->>W: Verified facts and retrieval outcomes
    opt Model available
        W->>M: Send rubric, pinned revision, and verified facts
        loop Bounded tool calls
            M-->>W: Request discovery, search, or document read
            W->>T: Validate request against active snapshot
            T->>G: Read in-scope files when needed
            G-->>T: Document or retrieval error
            T-->>W: Evidence IDs, coverage, and outcome
            W->>M: Return tool result and record activity
        end
        M-->>W: Five proposed judgments and citations
    end
    W->>P: Finalize five controls from facts, coverage, and judgments
    Note over P: Use UNKNOWN when missing evidence or a model error prevents a decision
    P-->>W: Validated control results and citations
    W-->>UI: Structured report and recorded tool activity
    UI-->>R: Five results and Markdown export
```

If the application cannot resolve the repository and commit, it stops with a repository access error. A document retrieval error after that point affects only the controls that depend on the missing evidence. The objective checks complete before the first model turn, so their results are available if the model review stops. The model selects which documents to inspect through the evidence tools.

Chat answers clear requests for published statuses, evidence, and remediation directly from the stored assessment. It checks named repositories and revisions before sharing findings. Common audit formats use the saved statuses and verbatim, line-addressable documentation. The model handles other questions with the stored report, recent conversation, and read-only tools for the active commit. It can cite a saved finding, a typed quote from that finding, or a new document excerpt. Quantitative replies use quoted measurements that cover the requested value, metric, and scope. Numbered lists and source labels are display structure. The app can use a relevant qualitative excerpt when it cannot verify a requested measurement. A question sent before an assessment initializes the same type of snapshot on its first turn.

## Module responsibilities

| Boundary | Responsibility |
| --- | --- |
| Streamlit UI | Accept repository URLs and questions. Display assessment progress, findings, document citations, and tool activity. Offer Markdown and PDF downloads. |
| Assessment and chat workflow | Resolve the snapshot, own session context, coordinate model calls, track coverage, and produce a report or answer. |
| Evidence tools and GitHub client | Validate tool arguments, bind calls to the selected repository and commit, and retrieve or rank in-scope evidence. Return retrieval outcomes and evidence IDs. |
| LLM adapter | Translate shared messages, tool calls, and tool results into Chat Completions or Anthropic Messages. |
| Rubric | Apply objective checks, validate document judgments and citations, and decide each control status from evidence and coverage. |
| Report rendering | Use the same frozen assessment data for Streamlit, Markdown, and PDF. Format citations as links to files and lines at the assessed commit. |

## Technical decisions

- **One application with testable modules.** The local demo has one application process. Plain Python interfaces let tests exercise GitHub retrieval, tool execution, and rubric decisions with mocked HTTP responses.
- **Model-selected evidence, validated findings.** The model chooses which documents to examine, judges semantic relevance, and proposes a status for each control. Python enforces the objective rubric and records conflicting proposals in an Agent review note. For document judgments, Python validates the response, confirms exact quotes, and derives source URLs from the active snapshot. Repository text is untrusted evidence.
- **Ranked retrieval with coverage tracked separately.** Use BM25 over source-addressable text chunks. BM25 and a local dense hybrid each found all eight expected sources in the top five across six labeled queries, and both preserved correct source locations. On this fixture, the additional embedding model added no measured retrieval benefit. A ranked excerpt can support a finding. The catalog includes readable documentation throughout the commit inventory, including unlinked files. An absence-based `FAIL` requires full review. Unreadable formats and unresolved documents named for a missing evidence kind can keep a decision at `UNKNOWN`.
- **Repository-scoped memory.** Keep conversation and evidence in session memory under the selected repository and commit. Chat distinguishes references to structured assessment findings from verbatim document citations. Report export provides a durable snapshot.
- **Bounded assessment scheduling.** Streamlit reports the current phase and completed tools. One follow-up can recover missing or unresolved document judgments using the original commit and remaining time, tool, and evidence budgets. `ASSESSMENT_TIMEOUT_SECONDS` defaults to a 600-second window for starting new model turns and tools. In-flight model calls keep their transport timeouts governed by `LLM_TIMEOUT_SECONDS`. The objective checks are available before model review. The adapter retries a transient gateway response once when the gateway allows a short delay. Unfinished document judgments become `UNKNOWN`.
- **Provider-neutral tool calling.** The workflow uses one model interface. The reviewer quickstart uses Jerouter over Chat Completions. Native Anthropic Messages is also supported.

See [GitHub REST repository contents](https://docs.github.com/en/rest/repos/contents) for pinned document retrieval and [GitHub source permalinks](https://docs.github.com/en/repositories/working-with-files/using-files/getting-permanent-links-to-files) for citation links.
