# Thndr Compliance Agent

Assess a public GitHub repository against five AI governance controls and ask questions about the evidence. The app uses GitHub REST to read files at a pinned commit and an LLM to select evidence tools and evaluate model documentation. Each finding includes a status, a reason, and a source or coverage note where applicable.

[Run locally](#run-locally) · [Whisper report](#whisper-report) · [Demo](#demo)

## Run locally

Run the setup from the repository root with Python 3.11 or later. The example uses `python3.11`. You can use `python3` if `python3 --version` reports a supported version.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
test -f .env || cp .env.example .env
```

The template selects the Jerouter endpoint and model used in the live Whisper verification. Set `API_KEY` in the ignored local `.env` to your Jerouter API key.

```dotenv
LLM_PROVIDER=openai
BASE_URL=https://je.jerouter.web.id/v1
MODEL=sensenova-flash-lite-unrestricted
API_KEY=your-jerouter-api-key
```

For direct OpenAI, set `BASE_URL=https://api.openai.com/v1`, `MODEL=gpt-5.4-mini-2026-03-17`, and use your OpenAI API key. Direct OpenAI verification is pending a direct API key. [OpenAI model reference](https://developers.openai.com/api/docs/models/gpt-5.4-mini)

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

`LLM_TIMEOUT_SECONDS` sets the network I/O timeout for each request attempt. Connection setup is capped at 45 seconds. The adapter can replay the same request once after HTTP 502, 503, or 529 if the gateway permits a short retry. `ASSESSMENT_TIMEOUT_SECONDS` controls how long an assessment can start new model turns and tools. Calls in progress keep their transport timeouts. HTTP 504 and 524 can also reflect an upstream gateway timeout.

## Whisper report

The included assessment used OmniRoute with model ID `deepseek-v4.1-flash`. It found **4 PASS, 1 FAIL, and 0 UNKNOWN** at commit `86098128c0b4f24f0e2aa2994de830614b474227`. Security failed because the reporting policy was absent at all three in-repository paths checked by the rubric.

[Download PDF](reports/whisper.pdf) · [Read Markdown](reports/whisper.md)

## Demo

The assessment screenshot and both downloads came from the same Chrome session. A separate Chrome session at the same commit shows a model-card quote about hallucinations and the Security follow-up under **Assessment findings**.

[Assessment screenshot](demo/whisper-assessment.png) · [Chat screenshot](demo/whisper-follow-up.png)

## Assess a repository

Enter `https://github.com/openai/whisper` at the top of the workspace and select **Run assessment**. The page shows when it is waiting for the model and which evidence tools have finished. Select **Model Documentation** and open a source link at the assessed commit. Use **Download Markdown report** or **Download PDF** to save the assessment. The repository toolbar displays the default branch and pinned commit across workspace pages.

If a finding is **UNKNOWN**, open **Evidence coverage** to see what the model reviewed and what blocked the decision. **Retry at this commit** keeps the assessed revision and retries failed reads. **Run assessment** resolves the current default branch. Both report formats preserve the commit, findings, and evidence coverage from the run that produced them.

The app checks README, licensing, and repository security policy first and includes the verified facts in the initial model request. The agent uses its evidence tools to assess the document controls. If the provider returns an unreadable assessment response, the agent asks once for a valid JSON judgment using the evidence already collected. If JSON omits a document judgment, the agent requests that judgment in the same bounded review. A judgment that stays missing or unreadable remains UNKNOWN.

When the agent's proposed status conflicts with an objective check, the finding and both exports show an **Agent review** note with the proposed status and the rubric's reason for retaining the published one.

Open **Chat** from the sidebar and ask “What does the Whisper model card say about hallucinations?” Open **Tool activity** for retrieval steps and **Sources** for verbatim excerpts. Questions such as “Why did Security fail?”, “What SPDX license did the report find?”, and “List all five statuses” can use the saved assessment without a model request. **Assessment findings** shows the published status, explanation, and checked paths where applicable.

For an audit handoff, ask for a five-line ledger or a Security ticket with Evidence, Change, Acceptance check, and Retest revision. Chat ties the result to the selected repository and commit. A deployment approval, rights to training recordings, or consent for a specific recording requires its own evidence. The five-control report records what the repository documents.

For questions that need more evidence, the model can retrieve files at the same commit. Chat checks a quoted value against the requested metric and scope before showing a number. If only a relevant qualitative statement can be verified, chat quotes that statement and identifies the missing measurement. One correction can reuse the evidence from a turn when the response format, references, or supported partial answer need repair. Select an entry in **Questions** to jump to that exchange. **New chat** clears the conversation and keeps the assessment available.

## Controls

| Control | Requirement |
| --- | --- |
| Documentation | A README contains non-whitespace text. |
| Licensing | GitHub identifies the repository license as MIT or Apache 2.0. |
| Model Documentation | The repository includes an identifiable model card with substantive model information. |
| AI Transparency | In-repo documentation describes intended use and at least one concrete limitation. |
| Security | The first existing policy at `.github/SECURITY.md`, `SECURITY.md`, or `docs/SECURITY.md` documents a concrete vulnerability reporting route. |

A control is **PASS** when evidence satisfies the requirement. It is **FAIL** when the completed applicable checks establish a gap. It is **UNKNOWN** when missing access, incomplete coverage, or an unverified judgment prevents a decision. Objective controls can still run during an LLM outage.

The Security check evaluates the policy text at the assessed commit. A concrete route can be a reporting email address, a linked submission form, or GitHub private vulnerability reporting. Mailbox delivery and form operation require independent checks.

### Model Documentation

A dedicated in-repo model card or a clearly identifiable model card section in the README qualifies when it gives a substantive description of the model. An empty heading or a link to an external card alone is insufficient. The AI Transparency control evaluates intended use and limitations separately, including when those are documented across multiple in-repo files.

## Tests and design

```sh
python -m pip install -e '.[dev]'
python -m pytest
```

Tests cover GitHub errors, pinned document retrieval, both model protocols, the tool loop, search, citation validation, chat isolation, and Markdown rendering. The suite uses mock HTTP responses and runs on demand before release. The application startup command does not run it. The gateway check above is a separate live test.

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

On 2026-11-26, a clean Python 3.11 checkout passed 165 tests. The configured OmniRoute model `deepseek-v4.1-flash` passed the live tool-call check. Two fresh Chrome sessions assessed Whisper at the commit shown above with four `PASS` and one `FAIL`. Both downloads were checked against the browser for matching results, assessment time, commit, and source destinations.

Chrome also verified a question before assessment with a pinned model-card citation and a follow-up that cited the Security assessment finding. The second repository, `openai/tiktoken`, completed with two `PASS` and three `FAIL`. In a controlled Chrome run, persistent HTTP 503 preserved the objective results and a same-commit retry recovered the document decisions using cached GitHub evidence.

The final live run with `deepseek-v4.1-flash` passed all eight labeled cases. It had zero mismatches, gateway-blocked cases, or skipped cases. All six assessment cases also matched the Documentation, Licensing, and Security labels.

| Case | Observed document or chat result |
| --- | --- |
| Complete model card | Both document controls `PASS` with pinned citations |
| Model card in README | Model Documentation `PASS` with a pinned citation and AI Transparency `FAIL` after full review |
| Bare model-card heading | Both document controls `FAIL` after full review |
| Link-only model card | Both document controls `FAIL` after full review |
| Irrelevant benchmark constraint | Model Documentation `PASS` with a pinned citation and AI Transparency `FAIL` after full review |
| Rate-limited model-card read | Model Documentation `UNKNOWN` with the blocked file named and AI Transparency `PASS` with pinned README citations |
| Question before assessment | `answer` with a pinned model-card citation |
| Certification outside the rubric | `out_of_scope` |

### Whisper reviewer chat verification

On 2026-11-26, all ten reviewer questions passed in one Chrome session at Whisper commit `86098128c0b4f24f0e2aa2994de830614b474227`. The live model was `deepseek-v4.1-flash` through OmniRoute. The check covered the README quote, SPDX license, model-card type, separate intended-use and limitation citations, Security paths and actions, report summary, qualitative hallucination evidence, out-of-scope certification, and retest at a new commit. The final run returned the qualitative hallucination evidence directly from the verified model-card excerpt. The original Markdown download was byte-for-byte unchanged after the chat.

The full suite passed 187 tests. It covers report questions with an unavailable gateway, typed and conflicting references, and both verified numeric answers and quote-backed qualitative answers.

### Release verification on 2026-11-27

The clean Python 3.11 suite passed 217 tests. All 16 original pressure cases passed on replay, including the nine initially failing cases. The replay supplies a follow-up fixture response for assessments that now request a correction. All 13 controlled Chrome checks passed. These cover same-commit retry, PDF and Markdown downloads, session isolation, judgment recovery, unlinked limitations evidence, and unsupported chat measurements.

During the earlier Jerouter outage, the Whisper rerun returned six repository or scope responses and four gateway-blocked responses. Later the gateway listed 43 model IDs. An automatic function-call round trip with a generated value passed for 19 IDs. The five fastest were retested twice. `sensenova-flash-lite-unrestricted` was the fastest among candidates with three successful trials, with a 7.93-second median.

The selected model produced four `PASS`, one `FAIL`, and zero `UNKNOWN` at Whisper commit `86098128c0b4f24f0e2aa2994de830614b474227`. The first reviewer run passed 9 of 10 questions. The question about intended users hit a model response-format error when the saved assessment quote described only the model’s use. Chat now reuses an explicit audience statement from the cached source when available. The final assessment took 47.1 seconds and all 10 reviewer questions passed on the same commit. The live excerpts were independently verified at their pinned line ranges through GitHub REST.

### Reviewer follow-up

The follow-up passed 235 automated tests and all 12 controlled review scenarios. Chat renders cited findings from the saved assessment and checks whether explicitly requested revisions resolve to its pinned commit. The AI Transparency validator rejects benchmark-display behavior as evidence of a model limitation.

Two fresh Streamlit test sessions used `sensenova-flash-lite-unrestricted` through Jerouter.

| Repository | Assessed commit | Assessment | Chat checks |
| --- | --- | --- | --- |
| `openai/whisper` | `86098128c0b4f24f0e2aa2994de830614b474227` | 4 PASS, 1 FAIL | All 10 reviewer questions and 5 follow-up checks met expectations, including the control count, revision verification, and a request for Spanish-specific evidence. |
| `openai/tiktoken` | `79dc2c0533685b893616c78160b5d9e40876e724` | 2 PASS, 3 FAIL | All three questions received answers grounded in the saved report, covering licensing, model documentation coverage, and the combined Licensing and Security findings. |

### Audit chat verification

The suite passed 268 tests on Python 3.11. All 15 new controlled audit scenarios and all 28 earlier replay cases passed. The regression tests cover repository scope, negated cautions, closed or unspecified reporting routes, qualitative answers, audit format, and plain-text table cells.

At the same Whisper commit, all ten new live audit questions met expectations using `sensenova-flash-lite-unrestricted` through Jerouter. Seven distinct excerpts matched their pinned line ranges through GitHub REST. The first live assessment returned one `UNKNOWN` when a Model Documentation citation failed validation. The final run returned four `PASS`, one `FAIL` for Security, and zero `UNKNOWN`. Chrome verified table rendering and the pinned source link using a controlled fixture.

### Historical OmniRoute runs

| Run | Model | Passed | Mismatched | Gateway-blocked | Skipped |
| --- | --- | --- | --- | --- | --- |
| Baseline | `mac` | 8 | 0 | 0 | 0 |
| Baseline repeat | `mac` | 6 | 2 | 0 | 0 |
| Five-control review on 2026-11-25, two runs with the same result | `mac` | 0 | 0 | 1 | 7 |
| Gateway recovery before criterion clarification | `deepseek-v4.1-flash` | 7 | 1 | 0 | 0 |
| Inline model-card clarification | `deepseek-v4.1-flash` | 7 | 1 | 0 | 0 |

The `mac` repeat returned `UNKNOWN` for the bare-heading and irrelevant-limitation cases. In both five-control review runs, the gateway stopped the first case after the objective checks completed. The first `deepseek-v4.1-flash` run missed the inline README model card. The next run passed that case and incorrectly accepted a benchmark-viewer constraint as a model limitation.
