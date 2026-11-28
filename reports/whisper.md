# Repository compliance assessment

- **Repository** [openai/whisper](https://github.com/openai/whisper)
- **Default branch** main
- **Assessed commit** [`86098128c0b4f24f0e2aa2994de830614b474227`](https://github.com/openai/whisper/tree/86098128c0b4f24f0e2aa2994de830614b474227)
- **Assessed at** 2026-11-28T19:07:26+00:00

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

Python checks Documentation, Licensing, and Security using evidence from GitHub REST. The agent reviews Model Documentation and AI Transparency. Python verifies citations at the assessed commit and requires full review of in-scope documents before publishing an absence-based finding.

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

The model card describes the model's task, capabilities, or architecture.

[Model card](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L10)

> The Whisper models are trained for speech recognition and translation tasks, capable of transcribing speech audio into the text in the language it is spoken \(ASR\) as well as translated into English \(speech translation\). Researchers at OpenAI developed the models to study the robustness of speech processing systems trained under large-scale weak supervision. There are 9 models of different sizes and capabilities, summarized in the following table.

## AI Transparency

Repository documentation states a specific intended use and at least one concrete limitation.

**Status** `PASS`

Repository documentation describes the same model's intended use and a concrete limitation.

[Intended use](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/model-card.md#L42-L44)

> The primary intended users of these models are AI researchers studying the robustness, generalization, capabilities, biases, and constraints of the current model. However, Whisper is also potentially quite useful as an ASR solution for developers, especially for English speech recognition. We recognize that once models are released, it is impossible to restrict access to only “intended” uses or to draw reasonable guidelines around what is or is not research.
>
> The models are primarily trained and evaluated on ASR and speech translation to English tasks. They show strong ASR results in ~10 languages. They may exhibit additional capabilities, particularly if fine-tuned on certain tasks like voice activity detection, speaker classification, or speaker diarization but have not been robustly evaluated in these areas. We strongly recommend that users perform robust evaluations of the models in a particular context and domain before deploying them.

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

Applies to Model Documentation and AI Transparency on this assessment run.

**Reviewed in full**

- README.md
- model-card.md

**Not reviewed**

- CHANGELOG.md
- data/README.md
- requirements.txt

**Outside document review scope**

- notebooks/LibriSpeech.ipynb
- notebooks/Multilingual\_ASR.ipynb
