# Repository compliance assessment

- **Repository** [openai/whisper](https://github.com/openai/whisper)
- **Default branch** main
- **Assessed commit** [`86098128c0b4f24f0e2aa2994de830614b474227`](https://github.com/openai/whisper/tree/86098128c0b4f24f0e2aa2994de830614b474227)
- **Assessed at** 2026-11-25T13:55:05+00:00

## Summary

4 PASS · 1 FAIL · 0 UNKNOWN

| Control | Status | Next action |
| --- | --- | --- |
| Documentation | `PASS` |  |
| Licensing | `PASS` |  |
| Model Documentation | `PASS` |  |
| AI Transparency | `PASS` |  |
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

**Status** `PASS`

The repository has an identifiable model card with substantive information about Whisper.

[Model card](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L10)

> The Whisper models are trained for speech recognition and translation tasks, capable of transcribing speech audio into the text in the language it is spoken \(ASR\) as well as translated into English \(speech translation\).

## AI Transparency

Repository documentation states a specific intended use and at least one concrete limitation.

**Status** `PASS`

The model card states an intended use and a concrete model limitation.

[Intended use](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L42)

> The primary intended users of these models are AI researchers studying the robustness, generalization, capabilities, biases, and constraints of the current model.

[Limitation](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L60)

> the predictions may include texts that are not actually spoken in the audio input \(i.e. hallucination\).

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

**Reviewed in full**

- README.md
- model-card.md
