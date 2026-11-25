# Repository compliance assessment

- **Repository** [openai/whisper](https://github.com/openai/whisper)
- **Default branch** main
- **Assessed commit** [`86098128c0b4f24f0e2aa2994de830614b474227`](https://github.com/openai/whisper/tree/86098128c0b4f24f0e2aa2994de830614b474227)
- **Assessed at** 2026-11-25T02:07:09+00:00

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

The repository has an identifiable model card with substantive information about the model.

[Open evidence 1](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L10)

> The Whisper models are trained for speech recognition and translation tasks, capable of transcribing speech audio into the text in the language it is spoken \(ASR\) as well as translated into English \(speech translation\).

## AI Transparency

Repository documentation states a specific intended use and at least one concrete limitation.

**Status** `PASS`

The model card specifies intended users and use, and describes concrete performance limitations.

[Open evidence 1](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L42)

> The primary intended users of these models are AI researchers studying the robustness, generalization, capabilities, biases, and constraints of the current model.

[Open evidence 2](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L60)

> the predictions may include texts that are not actually spoken in the audio input \(i.e. hallucination\).

## Security

The repository contains a security reporting policy.

**Status** `FAIL`

No repository security policy was found in .github/SECURITY.md, SECURITY.md, docs/SECURITY.md.

**Next step** Add SECURITY.md with instructions for reporting vulnerabilities.

## Evidence coverage

Applies to Model Documentation and AI Transparency on this assessment run.

**Reviewed in full**

- README.md
- model-card.md
