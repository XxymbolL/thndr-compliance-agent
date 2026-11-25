# Repository compliance assessment

- **Repository** [openai/whisper](https://github.com/openai/whisper)
- **Default branch** main
- **Assessed commit** [`86098128c0b4f24f0e2aa2994de830614b474227`](https://github.com/openai/whisper/tree/86098128c0b4f24f0e2aa2994de830614b474227)
- **Assessed at** 2026-11-25T06:37:02+00:00

## Summary

2 PASS · 1 FAIL · 2 UNKNOWN

| Control | Status | Next action |
| --- | --- | --- |
| Documentation — Nonempty README | `PASS` |  |
| Licensing | `PASS` |  |
| Model Documentation | `UNKNOWN` | Retry when the model API is available. |
| AI Transparency | `UNKNOWN` | Retry when the model API is available. |
| Security | `FAIL` | Add SECURITY.md with instructions for reporting vulnerabilities. |

## Scope and methodology

The Thndr repository rubric evaluates five controls against public evidence at the assessed commit. Security scope covers reporting policies inside the assessed repository.

Evidence is retrieved through GitHub REST. Python checks Documentation, Licensing, and Security. The model evaluates Model Documentation and AI Transparency, and Python verifies that its citations quote retrieved evidence at the assessed commit. Findings based on missing documentation require full review of the applicable evidence.

- `PASS` means the evidence supports the criterion.
- `FAIL` means completed checks identified a gap.
- `UNKNOWN` means incomplete evidence or verification prevented a decision.

## Documentation

The repository contains a README with non-whitespace text.

**Status** `PASS`

The README at the assessed commit contains non-whitespace text.

[Open evidence 1](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/README.md#L1)

> \# Whisper

## Licensing

The repository uses MIT or Apache 2.0.

**Status** `PASS`

GitHub identifies the repository license as MIT.

[Open evidence 1](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/LICENSE)

## Model Documentation

A dedicated model card or a clearly identifiable README model card section describes the model.

**Status** `UNKNOWN`

Could not connect to the LLM API or the request timed out.

**Next step** Retry when the model API is available.

## AI Transparency

Repository documentation states a specific intended use and at least one concrete limitation.

**Status** `UNKNOWN`

Could not connect to the LLM API or the request timed out.

**Next step** Retry when the model API is available.

## Security

The repository contains a security reporting policy.

**Status** `FAIL`

The repository checks confirmed that a security reporting policy was absent at the assessed commit.

**Paths checked at the assessed commit**

- `.github/SECURITY.md` — Not found
- `SECURITY.md` — Not found
- `docs/SECURITY.md` — Not found

**Next step** Add SECURITY.md with instructions for reporting vulnerabilities.

**Retest** Re-run the assessment at the commit that adds the policy.

## Evidence coverage

Applies to Model Documentation and AI Transparency on this assessment run.

**Not reviewed**

- README.md

**Discovery and limits**

- The model did not request document discovery or review.
