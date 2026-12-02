# OpenSilence for Mac

[Download OpenSilence.dmg](https://github.com/efekurucay/opensilence/releases/download/macos-0.1.10/OpenSilence.dmg) · Apple silicon · macOS 14 or later

OpenSilence is a menu bar app for camera-based silent speech. It runs recognition on
your Mac and can insert the result into the focused text field. The free dictation
model is English and experimental. The app reads video only. The [camera and
acoustic fusion experiments](fusion.md) are available as research tools.

## Install and dictate

1. Open the DMG and drag **OpenSilence** to Applications. Open the app from Applications.
2. Click **Download Model** in Settings. The first setup downloads the upstream vision
   models and the local runtime. Allow about 1.5 GB of download and 3 GB of disk space.
3. Click **Allow Camera**. For automatic insertion or the optional hold shortcut,
   click **Request Accessibility…**. In **System Settings → Privacy & Security**,
   allow OpenSilence under **Accessibility** or **Device Control and Data Access**,
   depending on your macOS version. Add OpenSilence from **Applications** if it
   is missing from the list.
4. Focus a text editor. Press **⌘⌥⇧D**, wait for **Mouth your phrase**, silently form
   the words facing the camera, then press the shortcut again. The app ends a take after
   ten seconds. Choose another combination in **Settings → Recording shortcut**.
   The menu bar also shows the active shortcut alongside **Start silent recording**.
5. To use a single modifier, turn on **Hold right Command to dictate** in Settings.
   Hold the right Command key, wait for the recording indicator, mouth your phrase
   and release. A key combination in progress cancels the hold capture.

The preview is ad hoc signed. If macOS blocks a downloaded copy, follow Apple's
[Open Anyway instructions](https://support.apple.com/en-us/102445) for OpenSilence
after attempting to open it.

Results appear as drafts by default. When the original editor and selection are
still focused, the app shows up to three candidates for 20 seconds. Press
**⌘⌥1**, **⌘⌥2** or **⌘⌥3** to insert that candidate at the original caret.
Open **Review Last Result…** to edit or copy the draft after the panel closes.
Each new dictation or command take clears the current draft.

Inserting with a numbered shortcut or copying an exact candidate in **Review
Last Result…** saves that choice on this Mac. If a future take shows the same
first candidate and includes your preferred alternative, that alternative moves
to the top. The recognition model's weights stay fixed.

You can opt in to **Automatically insert unreviewed results** in Settings.
The keyboard candidate panel appears for drafts that have not been inserted.
OpenSilence checks the original app, focused accessibility element and selection
before inserting. Secure fields and editors that do not expose their selection are
excluded.
When a dictation take has little variation in lip motion, its text stays available
for manual review. This helps keep mouth movements such as a yawn
from sending text to the editor. In prerecorded checks, the motion rule withheld
30 of 31 trackable yawns from automatic insertion eligibility. All 220 silent
takes met both motion requirements at the source rate. At half rate, 2 of the 220
takes shifted to review. The silent takes came from one SoniSpeech participant.
The yawns and normal driving were recorded by 32 YawDD participants.
[Review gate measurements](results/dictation-review-motion.json)

```sh
runs/visual/.venv/bin/python -m scripts.benchmark_dictation_review
```

Where the editor exposes its text boundary, dictation separates adjacent words.
If the app uses the clipboard to paste, it restores the previous contents when
another process has not updated the clipboard in the meantime.

The **Camera** submenu lets you choose a built-in camera, USB camera or iPhone
Continuity Camera when macOS lists it. **System Default** follows macOS. [Continuity Camera setup](https://support.apple.com/en-us/102546)

Keep your face in frame in even light and keep your lips visible.
Wait for **Mouth your phrase** after starting a take. **Face the camera** means
the face tracker needs a clearer view. The menu keeps the detailed reason after
a failed take. The app rejects
open dictation takes with insufficient visible lip movement. This was tested on
40 silent utterances and 40 fixed-mouth controls made from silent clips of one
participant. Live webcam behavior and different users need separate measurement.
See the [motion results](results/macos-dictation-motion.json) and [camera benchmarks](visual.md).

The stock English model had 67.7% word error rate on 40 held-out silent clips
from one SoniSpeech participant. Short personal calibration did not consistently
improve results on those clips. On 12 independently sourced, prepared mouth clips,
the stock model scored 38.5% word error rate and a head adapted to a SoniSpeech
participant scored 47.4%. These are small tests, with different capture pipelines.
The stock model is the default. Automatic endpoint trimming stays off. It saved
77–106 ms of median inference on simulated pauses but increased word errors. The
change on naturally padded takes was uncertain at the tested sample size.

The [FLARE comparison](results/flare-dictation.json) used 30 genuinely silent
full-face SoniSpeech clips from one participant. Auto-AVSR had 75.5% word error
rate, FLARE with mouth crops had 67.1%, and FLARE with mouth and face crops had
65.3%. All three modes produced zero exact transcripts. On 12 separately
sourced Heard mouth crops, FLARE made 29 edits across 78 reference words and
Auto-AVSR made 30, with one exact result each. The FLARE weights are available
separately for non-commercial use. This benchmark uses [Ke Wang's pinned FLARE
wrapper and its checkpoint conversion recipe](https://github.com/KeWang0622/silent-dictation/tree/23e266193062e27692a6a5ebdc4398ecdc47589b).

The [decoder confidence benchmark](results/dictation-confidence.json) tested
agreement between hypotheses and CTC token confidence. Its thresholds were
chosen on one SoniSpeech session and applied to four other sessions from the
same participant. At a 40% calibration coverage floor, agreement between greedy
and beam decoding retained 51 of 200 held-out takes, with 54.6% word error rate
among retained takes and zero exact transcripts. The full sample had 72.3% word
error rate. These confidence scores are not used for automatic insertion.

In the [frame-rate replay](results/camera-frame-rate.json), all 48 silent
takes matched their taught command at simulated 25, 15 and 10 frames per
second. Each session had a 20-phrase bank and one separately voiced example
per phrase. On those same takes, open dictation word error was 74.6% at 25 fps,
78.0% at 15 fps and 87.5% at 10 fps with nearest-frame resampling. Linear
interpolation did not recover the loss. The experiment reduces the rate after
mouth crops were prepared and does not measure live face tracking.

[Personal calibration](results/macos-dictation-calibration.json) ·
[Independent clips](results/macos-dictation-external.json) ·
[Beam hypothesis analysis](results/macos-dictation-oracle.json) ·
[Endpoint trimming](results/macos-dictation-endpoint.json)

After [setting up the CLI visual runtime](visual.md), use the following benchmark
entry points. The external comparison also accepts `--ctc-head` with a head
exported by the [CTC training recipe](visual.md#silent-video-adaptation).

```sh
uv pip install --python runs/visual/.venv/bin/python 'sentencepiece==0.2.3'
runs/visual/.venv/bin/python -m scripts.benchmark_macos_dictation calibration
runs/visual/.venv/bin/python -m scripts.benchmark_macos_dictation oracle
runs/visual/.venv/bin/python -m scripts.benchmark_dictation_confidence --encoder-device mps
runs/visual/.venv/bin/python -m scripts.benchmark_frame_rate --encoder-device mps
runs/visual/.venv/bin/python -m scripts.benchmark_external_dictation --encoder-device mps
runs/visual/.venv/bin/python -m scripts.benchmark_mac_endpoints --encoder-device mps
runs/visual/.venv/bin/python -m scripts.benchmark_flare \
  --flare-wrapper runs/upstream/flare-dictation \
  --flare-weights runs/upstream/flare-dictation/models/flare_large/model.pt \
  --encoder-device mps
```

## Teach a personal command

1. Choose **Teach a Command…** from the menu. Enter exactly what the Mac should insert,
   such as `müziği aç`.
2. Start a take and silently mouth that phrase. Finish the take to save a visual example.
   Record several takes with small variations in lighting, position and pace.
3. Repeat for another distinct command. Select **Personal Commands** when you have
   at least two commands, then record as usual. Each successful take returns the
   text label of the closest learned example.

The Personal Commands menu shows progress until two distinct phrases have been
taught. Repetitions increase the example count for that phrase.

### Practice with new takes

Once two distinct phrases are taught, select **Practice Personal Commands…**.
Start and stop each take using the recording shortcut. Wait for the overlay to
show the instruction. The round uses two takes per phrase for up to four
taught phrases, one still-mouth control, and two untaught phrases of your
choice. The overlay displays capture issues such as lost face tracking when
they happen. Choose **Last Practice Results…** for scores and capture issue
counts. The round keeps results in memory and does not train on practice takes.

The [capture checks](results/capture-quality.json) use 60 genuinely silent,
full-face takes from one SoniSpeech participant. All 60 passed after a
simulated startup blackout was removed at the first face-tracking cue, and
all 60 passed at half the source frame rate. An interruption in the middle
of the video caused all 60 takes to be rejected. Replaying one still frame
per take produced no motion passes. The benchmark measures capture quality.

```sh
runs/visual/.venv/bin/python -m scripts.benchmark_capture_quality
```

If full-frame tracking loses the face, OpenSilence also searches the middle
of the camera frame. On 45 full-face silent clips, reducing the apparent face
size by half across four replay conditions gave 180/180 usable takes with
adaptive tracking and 133/180 with full-frame tracking. Blank frames never
started tracking. Repeated still frames were rejected by the motion check.
[Face tracking results](results/face-tracking.json)

```sh
runs/visual/.venv/bin/python -m scripts.benchmark_face_tracking
```

On 60 silent repeats enrolled from separate voiced recordings, the adaptive
tracker matched 180/180 perturbed replays across three lighting and position
conditions, compared with 155/180 using full-frame tracking. This comparison
uses a 20-phrase bank for each session, and no distance rejection. All 90
perturbed replays of untaught phrases also received a match with adaptive tracking.
[Command replay](results/camera-command-replay.json)

```sh
runs/visual/.venv/bin/python -m scripts.benchmark_camera_commands
```

Personal Commands can use Turkish labels and labels in other languages. The app
stores the label and visual embedding in the local Commands folder. It does
not save the raw camera frames or access a microphone.
Command results start in copy mode. After testing with a fresh set of takes,
you can turn on **Insert personal commands automatically** in Settings.

In **Personal Commands**, select **Match Varying Command Pace (Review Only)** to
use bounded dynamic time warping on your existing examples. The result stays
in **Review Last Result**. The [silent command benchmark](visual.md#variable-pace-command-matching)
shows where this option helped and where rejection needs more calibration.

## Build and verify

Use an Apple-silicon Mac with the Apple developer tools installed:

```sh
bash scripts/build-macos.sh
```

The DMG is written to `dist/macos/OpenSilence.dmg`. The DMG contains the native app,
Python worker, pinned Lipflow source and the runtime installer. It fetches the
model weights by checksum at first setup. The [model and dataset terms](visual.md#sources-and-rights)
apply to those external weights. For a configured Developer ID distribution build,
set `OPENSILENCE_SIGN_IDENTITY` to the signing identity and notarize the output.

The native code separates the [camera session](../macos/Camera.swift),
[worker pipe](../macos/Engine.swift), [keyboard and Accessibility integration](../macos/Input.swift),
[runtime installer](../macos/RuntimeInstaller.swift) and [interface](../macos/Interface.swift).
The Python worker reuses the
visual recognizer and personal command code. Audio and network transport are
outside the frame pipe.

To exercise the native frame pipe with a recorded clip and an existing runtime:

```sh
xcrun swiftc -swift-version 5 -target arm64-apple-macosx14.0 \
  macos/Engine.swift macos/tests/EngineSmoke.swift -o /tmp/opensilence-engine-smoke
/tmp/opensilence-engine-smoke "$HOME/Library/Application Support/OpenSilence/Runtime" \
  /Applications/OpenSilence.app/Contents/Resources /path/to/clip.mp4 0 4
```

With Accessibility access for the test host, check insertion in a temporary
AppKit editor and a WebKit form:

```sh
xcrun swiftc -swift-version 5 -target arm64-apple-macosx14.0 \
  macos/Input.swift macos/Engine.swift macos/tests/PasteSmoke.swift -o /tmp/opensilence-paste-smoke
/tmp/opensilence-paste-smoke
/tmp/opensilence-paste-smoke --web
```

The app keeps its setup log, runtime and command examples under
`~/Library/Application Support/OpenSilence`. Open **Show Setup Log** in Settings
if installation or the worker stops unexpectedly. **Repair Runtime** reinstalls
Python and the model dependencies while keeping your command examples.
