# Thndr Compliance Agent

Assess a public GitHub repository against five AI governance controls and ask questions about the evidence. The app uses GitHub REST to read files at a pinned commit and an LLM to select evidence tools and evaluate model documentation. Each finding includes a status, a reason, and a source or coverage note where applicable.

## Run locally

Run the setup from the repository root with Python 3.11 or later. The example uses `python3.11`. You can use `python3` if `python3 --version` reports a supported version.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
test -f .env || cp .env.example .env
```

Set `BASE_URL`, `API_KEY`, and `MODEL` in the local `.env`. Choose the base URL for your configured protocol.

| `LLM_PROVIDER` | API | Base URL |
| --- | --- | --- |
| `openai` (default) | OpenAI-compatible Chat Completions | API prefix, typically ending in `/v1` |
| `anthropic` | Anthropic Messages | Service root. The SDK adds `/v1/messages`. |

The reference gateway is OmniRoute. The selected model must support tool calls and accept tool results in a later turn. To confirm compatibility, run `python -m scripts.check_llm`. Set `GITHUB_TOKEN` if you need authenticated GitHub read limits. The local `.env` is ignored by Git.

```sh
python -m streamlit run app.py
```

## Assess a repository

Enter a public repository URL such as `https://github.com/openai/whisper` at the top of the workspace and select **Run assessment**. The **Assessment** page lists all five controls and their statuses. Select a control to inspect its evidence. Use **Download Markdown report** or **Download PDF** to save the assessment. The repository toolbar displays the default branch and pinned commit across workspace pages.

If a finding is **UNKNOWN**, open **Evidence coverage** to see what the model reviewed and what blocked the decision. **Retry at this commit** keeps the assessed revision and retries failed reads. **Run assessment** resolves the current default branch. Both report formats preserve the commit, findings, and evidence coverage from the run that produced them.

Open **Chat** from the sidebar before or after an assessment. For example, ask “What limitations are documented?” or “Why did the licensing control pass?” Follow-ups use the active repository and commit, along with verified findings and recent messages from that session. Tool calls appear as they finish. Open **Tool activity** above a reply to see the steps for that question. Select an entry in **Questions** to jump to that exchange. **New chat** clears the conversation and keeps the assessment available. **Activity** shows model tool calls and any fallback retrieval for the current commit.

## Whisper demo

The sample run recorded two `UNKNOWN` findings after a timeout from the configured model gateway. It also records the three completed objective checks.

- [Whisper report (Markdown)](reports/whisper.md)
- [Whisper report (PDF)](reports/whisper.pdf)
- [Assessment screenshot](demo/whisper-assessment.png)
- [Follow-up screenshot](demo/whisper-follow-up.png)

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

The application uses BM25. On the six labeled queries in the evaluation fixture, BM25 and hybrid search each found 8 of 8 expected sources in the top five and passed source citation checks. The fixture covers exact terms, paraphrases, and questions with evidence in two files. Results describe this fixture.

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

The command runs the production assessment and chat workflows with the configured model and mock GitHub responses at a fixed commit. It checks all five assessment statuses, the coverage behind negative or blocked findings, and whether citations quote the labeled evidence at that commit. Chat checks cover a factual answer before assessment and a certification request outside the rubric. A mismatch or gateway failure exits with status 1. The offline pytest suite checks the runner with scripted model responses. [Labeled cases](tests/fixtures/agent.json)

One live run through OmniRoute with the configured model ID `mac` passed **6 of 6 cases**. All 20 assessment statuses matched the labels, and all required citations matched the pinned fixture evidence.

| Case | Observed result |
| --- | --- |
| Dedicated model card | Model Documentation and AI Transparency both `PASS` with verified evidence. |
| README model card with a vague limitation | Model Documentation `PASS` with a README citation. AI Transparency `FAIL` after full review. |
| Bare model card heading | Model Documentation and AI Transparency both `FAIL` after full review. |
| Rate-limited model card | Model Documentation `UNKNOWN`, with the blocked file recorded. AI Transparency `PASS` with README citations. |
| Factual question before assessment | `answer` identified overlapping speakers and cited the model card at the pinned commit. |
| Certification outside the rubric | `out_of_scope`. |
