# Evaluation and data collection

Keep articulation, input modality and evaluation split visible in every report. RF-only inference on vocalized speech, silent sEMG, synthetic fixtures and wearable silent RF are separate experiments.

Published aggregate reports include counts and confusion tables for [Dresden held-out sessions](results/dresden-session.json), [Dresden held-out speakers](results/dresden-speaker.json) and [Somach silent mouthing](results/mouthing.json). The [synthetic sequence report](results/ctc-synthetic.json) includes predictions for the generated examples.

## Reproduce published-data benchmarks

The commands download the two archives used for these runs. The Dresden ZIP is 1.43 GB. Store downloads under an ignored directory. The commands are intended for a shell with curl and shasum.

```sh
mkdir -p runs/data
curl --fail --location --retry 3 \
  https://www.vocaltractlab.de/supplements/wagner-2022-scientific-reports-supplement.zip \
  -o runs/data/dresden.zip
curl --fail --location --retry 3 \
  https://codeload.github.com/Somach-Systems-Inc/semg-silent-speech/zip/5ad28f5bdca7e56610285ae9302f1890df5560e6 \
  -o runs/data/mouthing.zip
shasum -a 256 runs/data/dresden.zip runs/data/mouthing.zip

uv run opensilence benchmark-dresden runs/data/dresden.zip --split-by session > runs/dresden-session.json
uv run opensilence benchmark-dresden runs/data/dresden.zip --split-by speaker > runs/dresden-speaker.json
uv run opensilence benchmark-mouthing runs/data/mouthing.zip > runs/mouthing.json
```

| Archive | SHA-256 of the file used for the runs |
| --- | --- |
| Dresden | `924e0d32dbd5690f4c73f6a47fef64af0662e1448f58f0f7dbfe86cf70a6c38d` |
| Somach | `fcf8e4ff67326484b41d2cfb2641f9739dd45ac3e68b69839969948433b9c76f` |

### TU Dresden radar

Wagner et al., [*Silent speech command word recognition using stepped frequency continuous wave radar*](https://doi.org/10.1038/s41598-022-07842-9). The [authors' corpus and reader references](https://github.com/TUD-STKS/radar_based_command_word_recognition) describe both paths. OpenSilence reads the released complex radar samples directly from the ZIP and joins labels by full file stem. It uses the two transmission paths, a fixed selection of 32 frequencies, the nominal 100 Hz timing, and magnitude changes in dB. No audio data are loaded. The original clips were bounded with audio, and the words were spoken aloud. Both facts matter for interpreting the result.

- Session split uses sessions 1 and 2 for training and session 3 for testing independently for each speaker. Accuracy was 75.0% for S001 and 38.8% for S002, with a 56.9% mean across 1,000 test takes.
- Speaker split trains on one speaker and tests on the other with all sessions included. Accuracies were 2.33% and 1.73%, with a 2.03% mean across 3,000 test takes. The majority baseline is 2.0% in each fold. Two speakers cannot characterize population-wide performance.

### Somach facial sEMG

Carl Vincent Ladres Kho, [dataset description](https://github.com/Somach-Systems-Inc/semg-silent-speech/blob/5ad28f5bdca7e56610285ae9302f1890df5560e6/data/README.md), [CC BY 4.0 data license](https://github.com/Somach-Systems-Inc/semg-silent-speech/blob/5ad28f5bdca7e56610285ae9302f1890df5560e6/LICENSE-DATA). OpenSilence uses two electrode channels and transforms the raw ADC values into mean absolute deviations in ten-sample windows. Only the mouthing phase of each study is used. Labels include four silent commands and two controls. The split is within session for each study, with repetitions 1–35 for training and 36–50 for testing. This yielded 36/90 and 37/90 correct. The majority baseline is 15/90. Both studies use the same participant.

### Sequence software fixture

The CTC demo uses synthetic frames with simple character-specific patterns. With the README's 35-epoch command, seed 42, 60 train and 40 test examples, the run on Python 3.12 and PyTorch 2.15.0 produced 20 word edits across 70 reference words (28.6% WER). All test strings and speakers were held out. The fixture exercises sequence composition, alignment, serialization and scoring. Its WER is a software diagnostic on generated data.

## Collect the first silent RF corpus

1. Give each consenting participant a stable pseudonym. Create a new session after removing and refitting the hardware, and document fit, device settings, timestamp origin and setup. Keep identifying information and raw captures out of the source repo.
2. Start with four to six short commands. Include quiet rest, swallow, chew and head-motion controls with explicit labels. Randomize presentation across commands and controls. Record silent and vocalized reference takes separately and mark articulation explicitly. Use one take per file so the word recognizer sees bounded examples.
3. Hold out complete sessions to test refitting and complete people to test new users. Reserve a validation set for choosing settings. Record split membership before scoring the final test set. A repetition holdout within one session is a separate result.
4. For continuous text, use phrases from independent sources or pre-allocate disjoint prompts. Run `ctc-evaluate --require-unseen-text` alongside the participant holdout. Include proper names and numbers. WER sums word substitutions, insertions and deletions and divides by the number of reference words across the test set. This implementation normalizes Unicode and case, collapses whitespace and retains punctuation.
5. Report per-person counts, confusion and nuisance-condition errors alongside the headline score. A bounded classifier always returns a known class. If testing an always-on system, measure false activations per minute and detection delay on continuous recordings with a dedicated activity detector.

Run the generic command benchmark on directories of protocol files:

```sh
uv run opensilence benchmark captures/train captures/test --split-by speaker
```

The test directory must contain a disjoint set of participant IDs for a speaker split or disjoint participant/session pairs for a session split. Record placement, timestamps and the split design in any published result.
