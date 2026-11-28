# Thndr Compliance Agent

Assess public GitHub repositories against five AI governance controls and ask natural-language questions about the evidence. The app reads repository documents through GitHub REST and links findings to the assessed commit.

## Run locally

Use Python 3.11 or later. From the repository root, create an environment and install the app.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
test -f .env || cp .env.example .env
```

Set `BASE_URL`, `API_KEY`, and `MODEL` in `.env` using a tool-capable model from your provider.
Tool calling and structured outputs are handled by Pydantic AI. Use the Chat Completions endpoint
for an OpenAI-compatible gateway.

| `LLM_PROVIDER` | Protocol | Example base URL |
| --- | --- | --- |
| `openai` | OpenAI-compatible Chat Completions | `https://api.openai.com/v1` |
| `anthropic` | Anthropic Messages | `https://api.anthropic.com` |

The Whisper example was verified with `LLM_PROVIDER=openai` and `MODEL=bansos/glm-5.3-flash`
on an OpenAI-compatible gateway. Set `BASE_URL` to your gateway's API base and supply its key
locally. For other providers, select a model that supports function tools.

Set `GITHUB_TOKEN` in `.env` for authenticated GitHub REST requests and a higher quota.
A missing or blank token uses anonymous access for public repositories. Keep credentials in
the ignored `.env` or in environment variables.
Assessments default to a 600-second budget and chat turns to 90 seconds. Set `ASSESSMENT_TIMEOUT_SECONDS` or `CHAT_TIMEOUT_SECONDS` in `.env` to override them. `LLM_TIMEOUT_SECONDS` caps the provider's individual HTTP operations.

```sh
python -m streamlit run app.py
```

## Assess and ask questions

1. Enter a public repository URL such as `https://github.com/openai/whisper` and select **Run assessment**.
2. Select a control to review its explanation, evidence links, and next steps. Download the same assessment as Markdown or PDF.
3. Open **Chat** to ask about repository documents, source code, or assessment results. Try
   “What does the model card say about hallucinations?” or “How does Whisper choose CPU/GPU when
   loading a model?” Open **Sources** for excerpts, **Assessment findings** for saved decisions,
   and **Activity** for completed tool calls.

**Run assessment** resolves the current default branch. **Retry at this commit** retries an incomplete review against the saved revision.

## Controls

| Control | What satisfies it |
| --- | --- |
| Documentation | A README contains non-whitespace text. |
| Licensing | GitHub identifies the repository license as MIT or Apache 2.0. |
| Model Documentation | A dedicated model card or a clearly labeled README model card section describes the model. |
| AI Transparency | Repository documents state a specific intended use and at least one concrete limitation. |
| Security | The first existing file at `.github/SECURITY.md`, `SECURITY.md`, or `docs/SECURITY.md` contains non-whitespace text. |

**PASS** means evidence satisfies the criterion. **FAIL** means completed checks establish a gap. **UNKNOWN** means incomplete evidence or verification prevents a decision.

## Whisper example

The included report assesses `openai/whisper` at the commit recorded in the report.

- [Markdown report](reports/whisper.md) · [PDF report](reports/whisper.pdf)
- [Assessment screenshot](demo/whisper-assessment.png) · [Chat screenshot](demo/whisper-follow-up.png)

## Tests and architecture

A document-based **FAIL** requires a complete inventory and full review of the in-scope candidates. Coverage lists generic notebooks outside documentation directories as outside scope when the notebook has no model-card or disclosure name and no candidate document links to it. Relevant notebooks and other unsupported document formats still block an absence finding.

```sh
python -m pip install -e '.[dev]'
python -m pytest
```

The tests use local fixtures and mocked GitHub and LLM responses. See the [architecture](docs/architecture.md) for the tool loop, evidence checks, and design decisions.
