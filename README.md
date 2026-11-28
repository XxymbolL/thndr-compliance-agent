# Thndr Compliance Agent

Assess public GitHub repositories against five AI governance controls and ask follow-up questions. Findings and citations refer to the assessed commit.

## Whisper demo

The sample assessment found **4 PASS, 1 FAIL, and 0 UNKNOWN**. The Security check found no `SECURITY.md` at the supported paths.

[Markdown report](reports/whisper.md) · [PDF report](reports/whisper.pdf)

![Whisper assessment showing five control results and document coverage](demo/whisper-assessment.png)

<details>
<summary>Chat demo</summary>

![Follow-up question about Whisper with a cited answer](demo/whisper-follow-up.png)

</details>

## Run locally

From the repository root, create a virtual environment with Python 3.11 or later.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
test -f .env || cp .env.example .env
```

Set `LLM_PROVIDER`, `BASE_URL`, `API_KEY`, and a tool-capable `MODEL` in your local `.env`.

| `LLM_PROVIDER` | API | Example `BASE_URL` |
| --- | --- | --- |
| `openai` | OpenAI-compatible Chat Completions | `https://api.openai.com/v1` |
| `anthropic` | Anthropic Messages | `https://api.anthropic.com` |

Set `GITHUB_TOKEN` for a higher GitHub API quota. A blank token uses anonymous access. Keep credentials in the ignored `.env` or in environment variables. Timeout overrides are listed in [`.env.example`](.env.example).

```sh
python -m streamlit run app.py
```

## Assess and ask questions

1. Enter a public repository URL such as `https://github.com/openai/whisper` and select **Run assessment**.
2. Select a control to inspect its evidence, decision, and remediation. Download the report as Markdown or PDF.
3. In **Chat**, ask “What does the model card say about hallucinations?” Open **Sources** to check the citations.

**Retry at this commit** repeats an incomplete assessment against the same revision.

## Controls

| Control | PASS criterion |
| --- | --- |
| Documentation | A README contains non-whitespace text. |
| Licensing | GitHub identifies the repository license as MIT or Apache 2.0. |
| Model Documentation | A dedicated model card or a README section labeled “Model Card” describes the model. |
| AI Transparency | Repository documents identify a specific intended use or audience and a concrete limitation for the same model. |
| Security | The first existing file at `.github/SECURITY.md`, `SECURITY.md`, or `docs/SECURITY.md` contains non-whitespace text. |

**FAIL** means completed checks establish a gap. **UNKNOWN** means incomplete evidence or verification prevents a decision.

## Architecture

Streamlit runs the Python backend in one process to keep setup simple. Each session keeps its assessment and chat tied to one Git commit so citations remain reproducible as the default branch changes.

Python checks the README, license, and `SECURITY.md` through GitHub REST. Security checks for non-whitespace file content at the supported paths. A Pydantic AI agent selects evidence through bounded, read-only tools for the two document controls and chat. Python validates citation ranges against the text supplied to the agent, and a tool-free model pass checks whether the evidence supports the decision or claim.

A document-based **FAIL** requires a complete inventory and full review of the in-scope candidates. Coverage lists generic notebooks outside documentation directories as outside scope when the notebook has no model-card or disclosure name and no candidate document links to it. Relevant notebooks and other unsupported document formats still block an absence finding.

## Tests

```sh
python -m pip install -e '.[dev]'
python -m pytest
```

Tests use mocked GitHub and model responses and run without API credentials.
