# OpenSilence sensor fusion

This experiment combines the camera with a second view of the same articulation. The second input can be a laptop's active acoustic return, a phone camera, or a separate RF reader that writes the OpenSilence recording format. The prototype recognizes a short list of trained commands. Open-vocabulary visual dictation remains available via the [camera mode](visual.md).

## How it works

The camera records a short take and reduces aligned mouth crops to 12 × 12 grayscale features. For the acoustic route, the computer speaker emits a brief 3 kHz-wide chirp every 40 ms. Matched filtering estimates the change in return strength at different delays. We reject recordings with weak probe correlation or less than 6 dB of matched-filter contrast over an inter-pulse control. These are provisional engineering thresholds. Neither the microphone waveform nor the full camera frames are written to disk.

The two sensors rank the same command labels independently. Normalize their distances by the mean distance across candidate classes, then weight and sum the distances. With a validation set the software selects a weight from 0 to 1 and prefers the lower sensor weight in a tie. Use disjoint train, validation and test sessions. Weight zero selects only the camera scores. The predictor also accepts camera features alone when the second recording is missing. Prediction scores are not probabilities.

This is OpenSilence's experimental implementation. The ingredients have established precedents. [SoundWave](https://www.microsoft.com/en-us/research/project/soundwave-using-the-doppler-effect-to-sense-gestures/) measured reflections with ordinary speakers and microphones. [HPSpeech](https://czhang.org/assets/pdf/HPSpeech.pdf) used near-ear acoustic sensing for silent commands. [Ribeiro et al.](https://www.isca-archive.org/interspeech_2021/ribeiro21_interspeech.html) studied ultrasound and video together for silent speech.

## Try the hardware you have

Install the [visual runtime](visual.md) first. List the available microphone and speaker without opening either.

```sh
runs/visual/.venv/bin/python -m opensilence.fusion_capture devices
```

Use the built-in speaker and microphone first. Take off headphones for this bench check and set playback volume low. Some people can hear the probe, especially the lower test bands. Replace the indices with the ones your Mac reports.

```sh
runs/visual/.venv/bin/python -m opensilence.fusion_capture audio-check --input 0 --output 1
runs/visual/.venv/bin/python -m opensilence.fusion_capture capture runs/fusion/train take-01 \
  --input 0 --output 1 --speaker p01 --session a --prompt "aç"
```

The microphone activation and acoustic emission for a paired take start after pressing **Space** in the preview. For inference a low-quality acoustic channel can be omitted with `--allow-camera-only`. A model for the camera features is still required. If the built-in audio route cannot pass the bench check, two existing cameras provide a second way to prepare paired inputs. Record the same take from the front and a second angle with both lips visible. Use a clear shared visual start cue so you can select the start time for each video.

```sh
runs/visual/.venv/bin/python -m opensilence.fusion_capture import-cameras \
  runs/fusion/train take-01 --front mac.mp4 --side phone.mp4 \
  --front-start 1.2 --side-start 0.8 --seconds 3 --speaker p01 --session a --prompt "aç"
```

With any second sensor, place the simultaneously captured takes in matching paths under `video/` and `sensor/`. Keep the same camera and sensor arrangement for a dataset. Record multiple examples per command across separate sessions, and use the same label for the two files from each take.

```sh
uv run python -m opensilence.fusion fit runs/fusion/train runs/fusion/model \
  --validation runs/fusion/validation
uv run python -m opensilence.fusion benchmark runs/fusion/train runs/fusion/test \
  --validation runs/fusion/validation
uv run python -m opensilence.fusion predict runs/fusion/model \
  runs/fusion/inference/video/take-20.jsonl runs/fusion/inference/sensor/take-20.jsonl
```

## What the experiments showed

- **MacBook Pro M5 built-in devices.** A stationary bench check used 48 kHz duplex audio and three probe bands. All failed the provisional thresholds. For 18–21 kHz, match was 0.12 and contrast 3.4 dB. For 15–18 kHz, they were 0.20 and 2.7 dB. For 12–15 kHz, they were 0.10 and −0.9 dB. These are checks of one route and environment. [Hardware measurements](results/fusion-laptop-audio.json)
- **Real synchronized data.** From Cornell's [SoniSpeech](https://doi.org/10.7298/xjjr-9m85) corpus, we took the first 20 matched prompts in `voiced_eval/session_001` and `silent_eval/session_001`. We trained one template per prompt on the voiced takes and tested on the silent takes. Camera matched 4/20, near-face ultrasound echo matched 2/20, and equal-weight fusion matched 2/20. The reference for uniform guesses was 1/20. This is closed-set retrieval on one participant. The echo recordings came from Cornell's specialized eyewear.
- **Pipeline controls.** In a synthetic test with two complementary channels each sensor independently scores 50%, and the fusion scores 100%. A separate synthetic test confirms calibration can give a misleading sensor zero weight. Those results check software behavior.
- **Two cameras.** The importer successfully wrote two valid protocol recordings when fed the same muted video twice. A comparison using different viewpoints still needs recordings from two actual cameras.

```sh
PYTHONPATH=. runs/visual/.venv/bin/python scripts/benchmark_fusion.py
```

The Cornell benchmark downloads only the selected files by byte range. Raw recordings remain in the local ignored runs directory and retain their dataset terms. [Real-data report](results/fusion-sonispeech.json)
