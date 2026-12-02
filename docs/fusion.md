# OpenSilence sensor fusion

This experiment combines the camera with a second view of the same articulation. The second input can be a laptop's active acoustic return, a phone camera, or a separate RF reader that writes the OpenSilence recording format. The prototype recognizes a short list of trained commands. Open-vocabulary visual dictation remains available via the [camera mode](visual.md).

## How it works

The camera records a short take and reduces aligned mouth crops to 12 × 12 grayscale features.
The chirp probe emits a 3 kHz-wide sweep every 40 ms. Matched filtering estimates the return
at different delays and checks contrast against an inter-pulse control. The carrier probe emits
18, 20 and 21 kHz tones together. It correlates each 40 ms block against sine and cosine at
each frequency to recover relative amplitude and phase. It requires at least 12 dB median
contrast over nearby frequency bins on each carrier. The two probes store derived features.
Microphone waveforms and full camera frames stay in memory during capture.

The two sensors rank the same command labels independently. Normalize their distances by the mean distance across candidate classes, then weight and sum the distances. With a validation set the software selects a weight from 0 to 1 and prefers the lower sensor weight in a tie. Use disjoint train, validation and test sessions. Weight zero selects only the camera scores. The predictor also accepts camera features alone when the second recording is missing. Prediction scores are not probabilities.

This is OpenSilence's experimental implementation. The ingredients have established precedents. [SoundWave](https://www.microsoft.com/en-us/research/project/soundwave-using-the-doppler-effect-to-sense-gestures/) measured reflections with ordinary speakers and microphones. [HPSpeech](https://czhang.org/assets/pdf/HPSpeech.pdf) used near-ear acoustic sensing for silent commands. [Ribeiro et al.](https://www.isca-archive.org/interspeech_2021/ribeiro21_interspeech.html) studied ultrasound and video together for silent speech.

## Try the hardware you have

Install the [visual runtime](visual.md) first. List the available microphone and speaker without opening either.

```sh
runs/visual/.venv/bin/python -m opensilence.fusion_capture devices
```

Use the built-in speaker and microphone first. Take off headphones for this bench check and set playback volume low and unmuted. Some people can hear the probe, especially the lower test bands. Replace the indices with the ones your Mac reports.

```sh
runs/visual/.venv/bin/python -m opensilence.fusion_capture tone-check --input 0 --output 1
runs/visual/.venv/bin/python -m opensilence.fusion_capture audio-check --probe carrier --input 0 --output 1
runs/visual/.venv/bin/python -m opensilence.fusion_capture capture runs/fusion/train take-01 \
  --probe carrier --input 0 --output 1 --speaker p01 --session a --prompt "aç"
```

The microphone activation and acoustic emission for a paired take start after pressing **Space** in the preview. For inference a low-quality acoustic channel can be omitted with `--allow-camera-only`. A model for the camera features is still required. If the built-in audio route cannot pass the bench check, two existing cameras provide a second way to prepare paired inputs. Record the same take from the front and a second angle with both lips visible. Use a clear shared visual start cue so you can select the start time for each video.

`tone-check` compares individual steady tones against adjacent frequency bins and quiet times.
A useful control is to repeat it at system mute. Detected carriers confirm coupling through
the audio route. They can include a strong direct speaker-to-microphone path. The key comparison
for speech is between separate rest and articulation takes. Capture stationary controls and
silent repetitions of each command with the same playback level, seating and camera geometry.
Leave room before and after the mouth movement. The carrier probe drops the first and last
200 ms of audio to avoid transitions. Temperature, head position and other motion can change
the return, so reserve a fresh session for testing and compare with camera alone.
`--probe chirp` selects the matched-filter bench.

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

- **MacBook Pro M5 built-in devices.** At 12% system output volume, individually played
  tones from 17 to 21 kHz showed about 16–17 dB contrast. Two four-second stationary
  captures with the three carriers playing together gave 46–48 dB median contrast at
  20–21 kHz. The 95th percentile of frame-to-frame phase changes for those carriers was
  at most 0.013 radians, and the muted control failed the contrast gate. Three chirp bands
  failed their matched-filter gate. These measurements establish stationary carrier detection
  on one 48 kHz route. [Hardware measurements](results/fusion-laptop-audio.json)
- **Real synchronized data.** From Cornell's [SoniSpeech](https://doi.org/10.7298/xjjr-9m85) corpus, we took the first 20 matched prompts in `voiced_eval/session_001` and `silent_eval/session_001`. We trained one template per prompt on the voiced takes and tested on the silent takes. Camera matched 4/20, near-face ultrasound echo matched 2/20, and equal-weight fusion matched 2/20. The reference for uniform guesses was 1/20. This is closed-set retrieval on one participant. The echo recordings came from Cornell's specialized eyewear.
- **Ultrasound feature comparison.** Median-centered, smoothed echo templates retrieved
  5/20 prompts in development session 001 and 5/20 in test session 009. The experiment
  used one voiced example per phrase, separate silent clips and one participant. Raw and
  temporal-derivative variants retrieved at most 3/20 per session. This result applies to
  the dataset's instrumented eyewear. [Template comparison](results/echo-templates-sonispeech.json)
- **Pipeline controls.** In a synthetic test with two complementary channels each sensor independently scores 50%, and the fusion scores 100%. A separate synthetic test confirms calibration can give a misleading sensor zero weight. Those results check software behavior.
- **Two cameras.** The importer successfully wrote two valid protocol recordings when fed the same muted video twice. The [personal command tool](visual.md#two-camera-views) can also compare learned features from a Mac and phone. A comparison using different viewpoints still needs recordings from two actual cameras.

```sh
PYTHONPATH=. runs/visual/.venv/bin/python scripts/benchmark_fusion.py
runs/visual/.venv/bin/python -m scripts.benchmark_echo_templates --session 001
runs/visual/.venv/bin/python -m scripts.benchmark_echo_templates --session 009
```

The Cornell benchmark downloads only the selected files by byte range. Raw recordings remain in the local ignored runs directory and retain their dataset terms. [Real-data report](results/fusion-sonispeech.json)
