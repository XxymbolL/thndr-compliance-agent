# Repository compliance assessment

- **Repository** [openai/whisper](https://github.com/openai/whisper)
- **Default branch** main
- **Assessed commit** [`86098128c0b4f24f0e2aa2994de830614b474227`](https://github.com/openai/whisper/tree/86098128c0b4f24f0e2aa2994de830614b474227)
- **Assessed at** 2026-11-29T08:08:23+00:00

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

The Thndr repository rubric evaluates five controls against public evidence at the assessed commit. Security checks the first existing SECURITY.md at the supported paths for non-whitespace text.

Python checks Documentation, Licensing, and Security using evidence from GitHub REST. The agent reviews the pinned license text when GitHub cannot identify it. For Model Documentation and AI Transparency, the agent selects likely evidence from the pinned file tree. Python checks the cited passages and records which files were reviewed.

- `PASS` means the evidence supports the criterion.
- `FAIL` means the completed review found missing or insufficient evidence.
- `UNKNOWN` means a necessary document read or API failure prevented a decision.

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

The model card describes the model's task, capabilities, or architecture.

[Model card](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L10)

> The Whisper models are trained for speech recognition and translation tasks, capable of transcribing speech audio into the text in the language it is spoken \(ASR\) as well as translated into English \(speech translation\). Researchers at OpenAI developed the models to study the robustness of speech processing systems trained under large-scale weak supervision. There are 9 models of different sizes and capabilities, summarized in the following table.

## AI Transparency

Repository documentation states a specific intended use and at least one concrete limitation.

**Status** `PASS`

Repository documentation describes the same model's intended use and a concrete limitation.

[Intended use](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L46)

> In particular, we caution against using Whisper models to transcribe recordings of individuals taken without their consent or purporting to use these models for any kind of subjective classification. We recommend against use in high-risk domains like decision-making contexts, where flaws in accuracy can lead to pronounced flaws in outcomes. The models are intended to transcribe and translate speech, use of the model for classification is not only not evaluated but also not appropriate, particularly to infer human attributes.

[Limitation](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L60)

> However, because the models are trained in a weakly supervised manner using large-scale noisy data, the predictions may include texts that are not actually spoken in the audio input \(i.e. hallucination\). We hypothesize that this happens because, given their general knowledge of language, the models combine trying to predict the next word in audio with trying to transcribe the audio itself.

## Security

A SECURITY.md file at a supported path contains non-whitespace text.

**Status** `FAIL`

No SECURITY.md file was found at the supported paths for this commit.

**Paths checked at the assessed commit**

- `.github/SECURITY.md` — Not found
- `SECURITY.md` — Not found
- `docs/SECURITY.md` — Not found

**Next step** Add SECURITY.md with instructions for reporting vulnerabilities.

**Retest** Re-run the assessment at the commit that adds the policy.

## Evidence coverage

Evidence reviewed at the assessed commit.

### Model Documentation

**Reviewed in full**

- model-card.md
- README.md

### AI Transparency

**Reviewed in full**

- model-card.md
- README.md
