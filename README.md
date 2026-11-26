# Thndr Compliance Agent

Assess a public GitHub repository against five AI governance controls and ask questions about the evidence. The app uses GitHub REST to read files at a pinned commit and an LLM to select evidence tools and evaluate model documentation. Each finding includes a status, a reason, and a source or coverage note where applicable.

[Run locally](#run-locally) · [Whisper report](#whisper-report) · [Demo](#demo)

## Run locally

Run the setup from the repository root with Python 3.11 or later. The example uses `python3.11`. You can use `python3` if `python3 --version` reports a supported version.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
test -f .env || cp .env.example .env
```

For a direct OpenAI setup, put the following in the ignored local `.env` and replace the placeholder with your OpenAI API key.

```dotenv
LLM_PROVIDER=openai
BASE_URL=https://api.openai.com/v1
MODEL=gpt-5.4-mini-2026-03-17
API_KEY=your-openai-api-key
```

OpenAI documents Chat Completions and function calling for this model. The included demo and live evaluation use OmniRoute. Direct OpenAI verification for this submission is pending a direct API key. Verify your setup with the tool-call round trip below. [Model reference](https://developers.openai.com/api/docs/models/gpt-5.4-mini)

For another provider, use its endpoint, tool-capable model ID, and API key with the matching protocol.

| `LLM_PROVIDER` | API | Base URL |
| --- | --- | --- |
| `openai` (default) | OpenAI-compatible Chat Completions | API prefix, typically ending in `/v1` |
| `anthropic` | Anthropic Messages | Service root. The SDK adds `/v1/messages`. |

The selected model must support tool calls and accept tool results in a later turn. Public repositories can be assessed anonymously. If GitHub returns a rate-limit error, set the optional `GITHUB_TOKEN` in the local `.env` and retry at the same commit.

```sh
python -m scripts.check_llm
python -m streamlit run app.py
```

For slower models, adjust these optional settings in your local `.env`.

```dotenv
LLM_TIMEOUT_SECONDS=180
ASSESSMENT_TIMEOUT_SECONDS=600
```

`LLM_TIMEOUT_SECONDS` controls how long a model call can wait for network I/O. Connection setup is capped at 45 seconds. `ASSESSMENT_TIMEOUT_SECONDS` controls how long an assessment can start new model turns and tools. Calls in progress keep their transport timeouts. If the gateway reports a timeout such as HTTP 504 or 524, check its upstream timeout separately.

## Whisper report

The included assessment used OmniRoute with model ID `mac`. It found **4 PASS and 1 FAIL** at commit `86098128c0b4f24f0e2aa2994de830614b474227`. The Security finding records the three checked paths for an in-repository reporting policy.

[Download PDF](reports/whisper.pdf) · [Read Markdown](reports/whisper.md)

## Demo

The follow-up shows the tool activity and a citation about hallucinations at the same commit as the included report.

[Assessment screenshot](demo/whisper-assessment.png) · [Chat screenshot](demo/whisper-follow-up.png)

## Assess a repository

Enter `https://github.com/openai/whisper` at the top of the workspace and select **Run assessment**. The page shows when it is waiting for the model and which evidence tools have finished. Select **Model Documentation** and open a source link at the assessed commit. Use **Download Markdown report** or **Download PDF** to save the assessment. The repository toolbar displays the default branch and pinned commit across workspace pages.

If a finding is **UNKNOWN**, open **Evidence coverage** to see what the model reviewed and what blocked the decision. **Retry at this commit** keeps the assessed revision and retries failed reads. **Run assessment** resolves the current default branch. Both report formats preserve the commit, findings, and evidence coverage from the run that produced them.

If the provider returns an unreadable assessment response, the agent asks once for a valid JSON judgment using the evidence already collected. If the response stays unreadable, the affected controls explain the format error.

When the agent's proposed status conflicts with an objective check, the finding and both exports show an **Agent review** note with the proposed status and the rubric's reason for retaining the published one.

Open **Chat** from the sidebar and ask “What does the Whisper model card say about hallucinations?” Open **Tool activity** to see retrieval steps and **Sources** for verbatim excerpts. A follow-up such as “Why did Security fail?” can cite **Assessment findings**, which shows the status, explanation, and checked paths. Chat can ask once for a correction when the reply has an invalid format or its references need repair. The correction reuses evidence from that turn. Select an entry in **Questions** to jump to that exchange. **New chat** clears the conversation and keeps the assessment available.

## Controls

| Control | Requirement |
| --- | --- |
| Documentation | A README contains non-whitespace text. |
| Licensing | GitHub identifies the repository license as MIT or Apache 2.0. |
| Model Documentation | The repository includes an identifiable model card with substantive model information. |
| AI Transparency | In-repo documentation describes intended use and at least one concrete limitation. |
| Security | The repository includes a security reporting policy at `.github/SECURITY.md`, `SECURITY.md`, or `docs/SECURITY.md`. |

A control is **PASS** when evidence satisfies the requirement. It is **FAIL** when the completed applicable checks establish a gap. It is **UNKNOWN** when missing access, incomplete coverage, or an unverified judgment prevents a decision. Objective controls can still run during an LLM outage.

### Model Documentation

A dedicated in-repo model card or a clearly identifiable model card section in the README qualifies when it gives a substantive description of the model. An empty heading or a link to an external card alone is insufficient. The AI Transparency control evaluates intended use and limitations separately, including when those are documented across multiple in-repo files.

## Tests and design

```sh
python -m pytest
```

Tests cover GitHub errors, pinned document retrieval, both model protocols, the tool loop, search, citation validation, chat isolation, and Markdown rendering. The suite uses mock HTTP responses. The gateway check above is a separate live test.

See the [architecture](docs/architecture.md) for the C4 diagrams, tool flow, evidence coverage, and design decisions.

## Retrieval evaluation

The application uses BM25. On the six labeled queries in the evaluation fixture, BM25 and hybrid search each found 8 of 8 expected sources in the top five in the original comparison. The current BM25 rerun also found 8 of 8 with verified line ranges. The hybrid rerun stalled while downloading the embedding model. The fixture covers exact terms, paraphrases, and questions with evidence in two files.

To reproduce the optional comparison, install the evaluation extra and run the script. It downloads a local embedding model on first use.

```sh
python -m pip install -e '.[eval]'
python -m scripts.evaluate_retrieval
```

## Agent decision evaluation

Configure the model and run the command from the repository root. [Local setup](#run-locally)

```sh
python -m scripts.evaluate_agent
```

The command runs the production assessment and chat workflows with the configured model and mock GitHub responses at a fixed commit. It checks statuses, coverage, and citations. The summary reports the model and counts cases that passed, completed with a mismatch, were interrupted by a gateway error, or were skipped. A mismatch or interrupted verification exits with status 1. [Labeled cases](tests/fixtures/agent.json)

### Latest checkout verification

On 2026-11-26, a clean Python 3.11 checkout passed 154 tests and the live tool-call check via OmniRoute with model ID `auto`. Chrome opened evidence from both report formats. The first Whisper session returned four `PASS` and one `FAIL`. The second returned two `PASS`, one `FAIL`, and two `UNKNOWN` after the model missed the required facts tool. The `openai/tiktoken` smoke test returned two `PASS`, one `FAIL`, and two `UNKNOWN`.

Live question-first chat opened a pinned model-card citation. The Security follow-up first returned an unverifiable reference, and a later live attempt hit HTTP 503. A controlled Chrome run verified both recovery paths and confirmed that the follow-up appeared under **Assessment findings**. The direct OpenAI dry run still requires a direct API key.

### Historical OmniRoute runs

| Run | Model | Passed | Mismatched | Gateway-blocked | Skipped |
| --- | --- | --- | --- | --- | --- |
| Baseline | `mac` | 8 | 0 | 0 | 0 |
| Baseline repeat | `mac` | 6 | 2 | 0 | 0 |
| Five-control review on 2026-11-25, two runs with the same result | `mac` | 0 | 0 | 1 | 7 |

The repeat returned `UNKNOWN` for the bare-heading and irrelevant-limitation cases. In both five-control review runs, the gateway stopped the first case after its three objective checks completed.
