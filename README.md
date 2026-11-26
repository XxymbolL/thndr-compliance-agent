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

## Assess a repository

Enter `https://github.com/openai/whisper` at the top of the workspace and select **Run assessment**. The page shows when it is waiting for the model and which evidence tools have finished. Select **Model Documentation** and open a source link at the assessed commit. Use **Download Markdown report** or **Download PDF** to save the assessment. The repository toolbar displays the default branch and pinned commit across workspace pages.

If a finding is **UNKNOWN**, open **Evidence coverage** to see what the model reviewed and what blocked the decision. **Retry at this commit** keeps the assessed revision and retries failed reads. **Run assessment** resolves the current default branch. Both report formats preserve the commit, findings, and evidence coverage from the run that produced them.

If the provider returns an unreadable assessment response, the agent asks once for a valid JSON judgment using the evidence already collected. If the response stays unreadable, the affected controls explain the format error.

When the agent's proposed status conflicts with an objective check, the finding and both exports show an **Agent review** note with the proposed status and the rubric's reason for retaining the published one.

Open **Chat** from the sidebar and ask “What does the Whisper model card say about hallucinations?” Open **Tool activity** to see the retrieval steps and **Sources** to inspect the verbatim excerpts. A follow-up such as “Why did Security fail?” can cite **Assessment findings**, which shows the status, explanation, and checked paths. Chat uses the active repository and commit, along with findings and recent messages from that session. Select an entry in **Questions** to jump to that exchange. **New chat** clears the conversation and keeps the assessment available. **Activity** shows model tool calls and any fallback retrieval for the current commit.

## Whisper demo

The live run used OmniRoute with model ID `mac`. It found **4 PASS and 1 FAIL** at commit `86098128c0b4f24f0e2aa2994de830614b474227`. The Security finding records the three checked paths for an in-repository reporting policy. The follow-up used the same commit and cites the Whisper model card on hallucinations.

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

The command runs the production assessment and chat workflows with the configured model and mock GitHub responses at a fixed commit. It checks all five assessment statuses, the coverage behind negative or blocked findings, and whether citations quote the labeled evidence at that commit. Chat checks cover a factual answer before assessment and a certification request outside the rubric. A mismatch or gateway failure exits with status 1. The offline pytest suite checks the runner with scripted model responses. [Labeled cases](tests/fixtures/agent.json)

The baseline below passed **8 of 8 cases** through OmniRoute with model ID `mac`. A repeat returned `UNKNOWN` for two expected negative findings, on the bare-heading and irrelevant-limitation cases.

Two live runs of the five-control review on 2026-11-25 used the same OmniRoute configuration. Both exited with status 1 and reported **0 of 8 cases passed** after the gateway returned a connection or timeout error.

| Cases | Outcome in both five-control review runs |
| --- | --- |
| `complete-model-card` | Documentation and Licensing `PASS`, Security `FAIL`. Both document controls returned `UNKNOWN` because the gateway did not return a judgment. |
| `readme-model-card`, `bare-model-card-heading`, `link-only-model-card`, `irrelevant-authentic-limitation`, `rate-limited-model-card`, `question-before-assessment`, `certification-outside-rubric` | Skipped after the first gateway error. |

| Case | Baseline result |
| --- | --- |
| Dedicated model card | Model Documentation and AI Transparency both `PASS` with verified evidence. |
| README model card with a vague limitation | Model Documentation `PASS` with a README citation. AI Transparency `FAIL` after full review. |
| Bare model card heading | Model Documentation and AI Transparency both `FAIL` after full review. |
| Link-only model card | Model Documentation and AI Transparency both `FAIL` after full review. |
| Authentic but irrelevant limitation | Model Documentation `PASS`. AI Transparency `FAIL` after full review because the fixture constrains the benchmark viewer. |
| Rate-limited model card | Model Documentation `UNKNOWN`, with the blocked file recorded. AI Transparency `PASS` with README citations. |
| Factual question before assessment | `answer` identified overlapping speakers and cited the model card at the pinned commit. |
| Certification outside the rubric | `out_of_scope`. |
