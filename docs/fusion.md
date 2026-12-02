# OpenSilence sensor fusion

This benchmark combines the camera with a second measurement of the same articulation. The second input can be headphone motion, an active acoustic return, a phone camera, or a separate RF reader that writes the OpenSilence recording format. It evaluates a short list of trained commands. Open-vocabulary visual dictation remains available via the [camera mode](visual.md).

## How it works

The camera records a short take and extracts aligned mouth crops. Acoustic capture defaults to
12 × 12 grayscale features. Headphone motion capture and acoustic capture with
`--learned-video` use the frozen Auto-AVSR visual encoder.
The chirp probe emits a 3 kHz-wide sweep every 40 ms. Matched filtering estimates the return
at different delays and checks contrast against an inter-pulse control. The carrier probe emits
18, 20 and 21 kHz tones together. It correlates each 40 ms block against sine and cosine at
each frequency to recover relative amplitude and phase. It requires at least 12 dB median
contrast over nearby frequency bins on each carrier. The two probes store derived features.
Microphone waveforms and full camera frames stay in memory during capture.

The two sensors rank the same command labels independently. Normalize their distances by the mean distance across candidate classes, then weight and sum the distances. With a validation set the software selects a weight from 0 to 1 and prefers the lower sensor weight in a tie. Use disjoint train, validation and test sessions. Weight zero selects only the camera scores. The predictor also accepts camera features alone when the second recording is missing. Prediction scores are not probabilities.

This is OpenSilence's experimental implementation. The ingredients have established precedents. [SoundWave](https://www.microsoft.com/en-us/research/project/soundwave-using-the-doppler-effect-to-sense-gestures/) measured reflections with ordinary speakers and microphones. [HPSpeech](https://czhang.org/assets/pdf/HPSpeech.pdf) used near-ear acoustic sensing for silent commands. [Ribeiro et al.](https://www.isca-archive.org/interspeech_2021/ribeiro21_interspeech.html) studied ultrasound and video together for silent speech.

## Try the hardware you have

Install the [visual runtime](visual.md) first.

### Headphone motion on macOS

Build the recorder, connect and wear a motion-capable headset, and make it the Mac's audio
output. The passive check reports Core Motion availability and permission status. Verify a
live stream with a paired take. The recorder uses rotation and acceleration and does not
open the microphone. [Apple Core Motion](https://developer.apple.com/documentation/coremotion/cmheadphonemotionmanager)

```sh
bash scripts/build-headphone-motion.sh
runs/visual/.venv/bin/python -m opensilence.fusion_capture motion-check
runs/visual/.venv/bin/python -m opensilence.fusion_capture capture-motion runs/motion/train take-01 \
  --speaker p01 --session a --prompt "yeni not"
```

Grant Motion & Fitness and camera access when macOS requests them. In the camera preview,
wait for the Space prompt, press Space, then mouth the phrase silently. The files contain
camera embeddings and six motion channels. Movement timestamps use the sensor sample
intervals and an offset estimated from host receipt. This preserves sample spacing when
Bluetooth deliveries bunch together. Absolute sensor-to-camera latency still needs to be
measured on hardware. Full camera frames stay in memory. Interrupted streams and a change
of earbud during a take reject the paired capture.

### Active acoustic return

List the available microphone and speaker without opening either.

```sh
runs/visual/.venv/bin/python -m opensilence.fusion_capture devices
```

Use the built-in speaker and microphone first. Take off headphones for this bench check and set playback volume low and unmuted. Some people can hear the probe, especially the lower test bands. Replace the indices with the ones your Mac reports.

```sh
runs/visual/.venv/bin/python -m opensilence.fusion_capture tone-check --input 0 --output 1
runs/visual/.venv/bin/python -m opensilence.fusion_capture audio-check --probe carrier --input 0 --output 1
runs/visual/.venv/bin/python -m opensilence.fusion_capture capture runs/fusion/train take-01 \
  --probe carrier --input 0 --output 1 --learned-video --speaker p01 --session a --prompt "aç"
```

The microphone activation and acoustic emission for a paired take start after pressing **Space** in the preview. For inference a low-quality acoustic channel can be omitted with `--allow-camera-only`. A model for the camera features is still required. If the built-in audio route cannot pass the bench check, two existing cameras provide a second way to prepare paired inputs. Record the same take from the front and a second angle with both lips visible. Use a clear shared visual start cue so you can select the start time for each video.

A wired or USB microphone is a candidate if its input path passes the same
carrier test. Bluetooth headphone playback and two-way microphone use can
select different audio profiles. Test the actual input and output together,
since a nominal sample rate cannot establish that the 18–21 kHz carriers
survive the route. Core Motion uses the headset's separate motion stream.
[Apple's Bluetooth audio guidance](https://support.apple.com/en-us/102217)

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

### Evaluate and fit

```sh
uv run python -m opensilence.fusion fit runs/fusion/train runs/fusion/model \
  --validation runs/fusion/validation
uv run python -m opensilence.fusion benchmark runs/fusion/train runs/fusion/test \
  --validation runs/fusion/validation
uv run python -m opensilence.fusion predict runs/fusion/model \
  runs/fusion/inference/video/take-20.jsonl runs/fusion/inference/sensor/take-20.jsonl
```

For a rejection-aware comparison, include the same registered labels in train,
validation and test. Use separate recording sessions. Add unfamiliar phrases, stillness,
head turns, chewing and headset reseating to validation and test. Mark controls with
`--articulation control`, and use distinct prompts for unfamiliar phrases. The model selects a
fusion weight and acceptance margins on validation, with a 10% maximum validation false
accept rate by default. The held-out report counts correct, wrong, rejected and false
accepted takes separately. The limit applies to validation and the held-out report measures
how it transfers.

```sh
uv run python -m opensilence.fusion benchmark runs/motion/train runs/motion/test \
  --validation runs/motion/validation --open-set
uv run python -m opensilence.fusion fit runs/motion/train runs/motion/model \
  --validation runs/motion/validation --open-set
```

An open-set model outputs `null` for a rejected prediction. If the caller supplies only
camera features, it uses the camera's separately calibrated margin.

## What the experiments showed

- **Headphone simulation.** For 24 actual silent TaL80 clips from three held-out
  speakers, a low-resolution pixel baseline scored 5/24. Simulated IMU and acoustic
  channels were driven by a camera-derived motion trace and subjected to independent
  noise and placement changes. The three reference runs with validation-selected
  weights scored 4/24, 6/24 and 6/24 with all channels available. Simulated reseating
  gave 4/24, 5/24 and 3/24. When both channels were unavailable the predictor used
  camera alone. A clean acoustic carrier also passed the quality gate with mouth
  coupling disabled. The simulation does not contain measurements from physical
  headphones. [Simulation report](results/headphone-simulation.json)
- **Learned camera on the same simulation.** With Auto-AVSR embeddings and
  bounded dynamic time warping, camera-only retrieval was 24/24. Adding the two
  simulated channels with validation-selected weights gave 22/24, 24/24 and
  22/24 under the reference condition. This comparison uses eight registered
  phrases and a fixed region in the presegmented videos. It measures closed-set
  retrieval and does not measure rejection or a physical headset.
  [Simulation report](results/headphone-simulation.json)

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
runs/visual/.venv/bin/python -m scripts.benchmark_headphone_simulation --learned-camera --encoder-device mps
runs/visual/.venv/bin/python -m scripts.benchmark_echo_templates --session 001
runs/visual/.venv/bin/python -m scripts.benchmark_echo_templates --session 009
```

The Cornell benchmark downloads only the selected files by byte range. Raw recordings remain in the local ignored runs directory and retain their dataset terms. [Real-data report](results/fusion-sonispeech.json)
