# Silent speech with a Mac or phone camera

The video mode reads English from visible mouth movements on your computer. The Mac's built-in camera is enough to start. A phone video works as an input file, and an iPhone may appear as an additional Mac camera when [Continuity Camera](https://support.apple.com/en-us/102546) is available. A wired or Bluetooth headset can stay connected for listening. The recognizer does not open its microphone.

## Start

From the repository on an Apple-silicon Mac with [uv](https://docs.astral.sh/uv/), run:

```sh
bash scripts/setup-visual.sh
./scripts/visual-camera.command
```

Setup downloads the published Auto-AVSR visual checkpoint (about 1 GB), checks its SHA-256 and installs a separate Python environment. Run the camera from Terminal and grant camera access if macOS requests it. Press **Space** inside the preview to start, mouth a short English sentence facing the camera, then press **Space** again. The result appears in the preview and terminal. Press **C** to copy the last result on a Mac or **Esc** to quit. The default take limit is eight seconds. Webcam face tracking runs during the take and holds the current grayscale frames and landmarks in memory.

To select a different camera exposed by macOS, run `./scripts/visual-camera.command --device 1`. Indices depend on the OS and attached devices. For any phone, copying a frontal clip to the computer is also supported:

```sh
runs/visual/.venv/bin/python -m opensilence.visual file phone-video.mp4 --start 0 --seconds 8
```

The tool decodes bounded clips on the CPU by default. On a compatible Mac, use the
Metal encoder with `--encoder-device mps` before `camera` or `file`. For example:

```sh
runs/visual/.venv/bin/python -m opensilence.visual --encoder-device mps camera
runs/visual/.venv/bin/python -m opensilence.personal --encoder-device mps camera runs/my-commands
```

The runtime reads only video frames and runs locally after setup. Auto-AVSR uses
MediaPipe-aligned mouth crops, a visual sequence encoder and a decoder with beam search.
The default runtime uses no separate language-model download. Visible lip motion and good
framing matter. The checkpoint is English. Turkish and continuous hands-free segmentation
need evaluation and a suitable model.

## Personal commands

Teach the recognizer which phrase to return for a mouth movement. The text label can be
any Unicode string. For example, `sesi azalt` can be a label assigned to your own recorded
example. The recognizer compares visual examples directly and does not tokenize the label.
A command returns text for review or copying.

```sh
runs/visual/.venv/bin/python -m opensilence.personal record runs/my-commands --label "müziği aç"
runs/visual/.venv/bin/python -m opensilence.personal record runs/my-commands --label "sesi azalt"
runs/visual/.venv/bin/python -m opensilence.personal camera runs/my-commands
```

Record each example silently while facing the camera. For very short commands,
leave a brief pause around the movement so the take lasts at least half a second.
**Space** starts and finishes a take,
**C** copies the result on a Mac, and **Esc** closes the preview. You can take several
examples of the same label before closing its recording window. Try at least two distinct
commands. Include multiple examples when your pace, lighting or position changes.
The examples store embeddings and the label in local `.npz` files. Webcam captures stay in
memory and the app opens no microphone.

Phone clips can be enrolled and tested from the terminal:

```sh
runs/visual/.venv/bin/python -m opensilence.personal learn-video runs/my-commands phone-enroll.mp4 \
  --start 1 --seconds 3 --label "sesi azalt"
runs/visual/.venv/bin/python -m opensilence.personal file runs/my-commands phone-test.mp4 \
  --start 2 --seconds 3
```

The model samples the Auto-AVSR encoder's trajectory at 32 equally spaced positions
and compares per-position cosine similarity across shifts of up to four positions.
Each command takes the score of its best
example, and the gap to the next different command is the margin. Lower distance
means a closer match. Use `--maximum-distance` or `--minimum-margin` to decline weak
or ambiguous predictions. The scores are similarity measurements. Choose thresholds
with a fresh batch of your registered phrases and unrelated mouth movements for your
own camera and lighting. The default distance threshold permits the entire distance range.

Use `record` or `learn-video` to save fresh takes of each registered label in
`runs/gate-known`. Save rest, unrelated silent phrases and other mouth movements in
`runs/gate-other` with an arbitrary label such as `control`. Estimate a distance threshold
from those folders:

```sh
runs/visual/.venv/bin/python -m opensilence.personal calibrate \
  runs/my-commands runs/gate-known runs/gate-other
```

Pass the reported `maximum_distance` as `--maximum-distance` to `camera` or `file`.
Check correct matches and unwanted matches on another fresh set before relying on the
threshold. The calibration command uses the front view's example bank.

### Two camera views

If macOS exposes the iPhone and webcam as two camera devices, enroll and test in
one preview. Replace the device indices with your pair:

```sh
runs/visual/.venv/bin/python -m opensilence.personal record runs/two-views \
  --device 0 --side-device 1 --label "sesi azalt"
# Repeat for a second label.
runs/visual/.venv/bin/python -m opensilence.personal camera runs/two-views --device 0 --side-device 1
```

The smaller preview shows the second camera. Live acquisition uses separate arrival
timestamps and processes the takes after you finish. Simultaneous device availability
depends on macOS and the camera route.

#### Import two clips

Record a take simultaneously with a Mac and a phone in two positions that can see your
lips. Choose the same movement interval in both clips with a shared visual start cue.
For each label, enroll a paired example with matching front and side videos, then test
on freshly recorded pairs:

```sh
runs/visual/.venv/bin/python -m opensilence.personal learn-video runs/two-views mac-enroll.mp4 \
  --start 1.1 --side-video phone-enroll.mp4 --side-start 1.8 --seconds 3 --label "sesi azalt"
# Repeat with a paired example of at least one other label.
runs/visual/.venv/bin/python -m opensilence.personal file runs/two-views mac-test.mp4 \
  --start 0.5 --side-video phone-test.mp4 --side-start 1.2 --seconds 3
```

The two views compare the take against separate example banks. If both track the mouth,
the recognizer averages each command's two distances. Set `--side-weight` to change the
relative weight when both cameras track. If tracking fails in one view, prediction uses the
remaining view. Command recognition rate from physically independent angles still needs
measurement. See [sensor fusion](fusion.md) for the separate acoustic bench.

### Personal-command benchmark

We enrolled the first 20 phrases of each SoniSpeech eval session with one voiced example
per phrase. We classified separate, silently articulated recordings of the same phrases.
All sessions are from one participant. The three test sessions have different phrases from
development session 001. Every session used its own enrollment examples.

| SoniSpeech session | Learned camera | Pixel baseline | Correct accepted with gate | Unregistered accepted with gate |
| --- | ---: | ---: | ---: | ---: |
| 001, development | 20/20 | 4/20 | 20/20 | 0/20 |
| 009, test | 20/20 | 7/20 | 18/20 | 0/20 |
| 013, test | 20/20 | 6/20 | 18/20 | 3/20 |
| 016, test | 20/20 | 4/20 | 17/20 | 1/20 |

The learned and pixel columns evaluate 20-way retrieval with the supplied clip boundaries.
The gate uses the same distance threshold in every row, chosen using only session 001.
The negative set is 20 other silently articulated phrases per session. It does not include
chewing, casual movements or idle camera video. On the three test sessions the gate
returned 53 correct registered matches out of 60 and falsely accepted 4 out of 60
unregistered phrases. [Result JSON](results/personal-commands.json)

For a timing stress test, we moved the extraction window 250 ms later on the known
phrases in test sessions 009 and 013. Directly aligned embeddings retrieved 19/40,
and allowing up to four positions of shift retrieved 40/40. The clips still came
from the same participant and the same cameras. This is controlled boundary jitter.
It does not measure unattended webcam segmentation or cross-speaker accuracy.

```sh
runs/visual/.venv/bin/python -m scripts.benchmark_commands --session 001 --timing-stress --calibrate
runs/visual/.venv/bin/python -m scripts.benchmark_commands --session 009 --timing-stress --maximum-distance 0.6054056
runs/visual/.venv/bin/python -m scripts.benchmark_commands --session 013 --timing-stress --maximum-distance 0.6054056
runs/visual/.venv/bin/python -m scripts.benchmark_commands --session 016 --maximum-distance 0.6054056
```

Related research includes [LipLearner](https://arxiv.org/abs/2302.05907), which studied
few-shot silent command enrollment from visual speech representations.

#### Variable pace command matching

On TaL1, one truly silent example per phrase from Day 1 was paired with new
silent examples from Day 6. The fixed-offset matcher found 18/20 and bounded
dynamic time warping found 20/20 top candidates on this development set. The
development data also selected the warping band.

On TaL80, eight shared silent phrases from ten held-out speakers yielded
52/80 versus 76/80 top candidates. Adding twelve enrolled distractor labels
changed the results to 41/80 versus 57/80. The closest-match rejection cutoff
selected on TaL1 accepted all 30 held-out unfamiliar phrases in that 20-label
configuration. These tests use presegmented lower-face videos. Match scores
from the two algorithms require separate calibration.
[TaL corpus](https://ultrasuite.github.io/data/tal_corpus/) ·
[Camera report](results/silent-camera.json) ·
[Subvox's constrained DTW approach](https://github.com/joeblau/subvox#how-decoding-works)

A larger test used separate enrollment and calibration speakers and 13 new
TaL80 speakers. It retained 20 enrolled labels, including eight shared labels
with test recordings. Raising enrollment from one to four examples for the
shared labels increased top-candidate accuracy from 69/104 to 100/104. A
gate selected on calibration speakers and based on the nearest unfamiliar
example accepted 90/104 correctly, accepted two wrong registered predictions,
and accepted 9/117 unfamiliar test phrases. The 5% limit was applied during
calibration. The unfamiliar test acceptance rate was 7.7%.
[Enrollment and rejection report](results/silent-rejection.json)

On a second holdout of 13 new TaL80 speakers, the locked 20-example model had
104/104 correct top candidates. Its gate gave 99/104 correct accepts, no wrong
registered accepts, and 1/117 unfamiliar accepts. The four-example comparator
on the same takes gave 103/104 correct top candidates, 101/104 correct accepts,
no wrong registered accepts, and 6/117 unfamiliar accepts. Both banks contained
20 labels, with test takes available for eight of them. The clips use a fixed
lower-face crop and supplied boundaries. [Expanded enrollment report](results/silent-enrollment.json)

#### Rejection with two taught commands

Each command had three examples. The test used all 28 pairs of eight shared
prompts. Each withheld clip was scored against all 28 command pairs. A cutoff
selected using six calibration participants was applied to 13 holdout participants
and another 17 audit participants.

| Rule | Correct accepts, audit | Untaught accepts, audit |
| --- | ---: | ---: |
| DTW closest match | 947/952 | 7,140/7,140 |
| Absolute distance | 532/952 | 167/7,140 |
| Distance relative to the runner-up | 666/952 | 104/7,140 |
| Distance relative to three untaught reference clips | 882/952 | 215/7,140 |
| Distance relative to nine untaught reference clips | 868/952 | 51/7,140 |

The nine-reference rule gave 714/728 correct accepts in the first group and
868/952 in the audit. Correct acceptance varied from 25% to 100% across audit
participants. The report distinguishes untaught shared prompts from each
participant's individual prompts. These are repeated comparisons of 289 unique
English lower-face recordings in the audit. The macOS app's review-only matcher
does not apply these cutoffs. [Results and thresholds](results/two-command-rejection.json)

```sh
runs/visual/.venv/bin/python -m scripts.benchmark_silent_camera --download --encoder-device mps
runs/visual/.venv/bin/python -m scripts.benchmark_silent_rejection --download --encoder-device mps
runs/visual/.venv/bin/python -m scripts.benchmark_silent_enrollment --download --encoder-device mps
runs/visual/.venv/bin/python -m scripts.benchmark_command_rejection --download --encoder-device mps
runs/visual/.venv/bin/python -m opensilence.personal calibrate \
  runs/commands/train runs/commands/validation-known runs/commands/validation-unknown --matcher dtw
runs/visual/.venv/bin/python -m opensilence.personal camera runs/commands/train --matcher dtw
```

### Command latency

We replayed two silent clips from session 009 through both the batch pipeline and the
webcam's incremental face-tracking path. On an Apple M5, with the model loaded and
three repetitions per clip, the median post-capture processing time was **0.71 s on
CPU** and **0.14 s with Metal**. Median batch processing was **2.19 s on CPU** and
**1.60 s with Metal**. The predicted labels agreed on both clips. This recorded-video
test leaves out webcam buffering, user interaction and model startup.
[Latency measurements](results/personal-command-latency.json)

```sh
runs/visual/.venv/bin/python -m scripts.benchmark_camera_latency
```

### Turkish command clips

We also tested the same template method on the [Visual Lip Reading Dataset in Turkish](https://doi.org/10.17632/4t8vs4dr4v.1).
We requested three enrollment and three test clips per class from separate halves of the
ordered clip IDs. This test uses archived images with at least 12 frames at a nominal 30 fps.
Tracking and clip availability yielded 17 enrollment examples across eight of the ten
classes and features for 22 test clips. The model correctly retrieved 20 labels out of
30 requested tests, counting unavailable clips and unregistered labels as failures.
The clips show vocalized speech and speaker identities were not used to partition them.
[Turkish command measurements](results/turkish-commands.json)

```sh
runs/visual/.venv/bin/python -m scripts.benchmark_turkish_commands
```

An exploratory comparison used 31 further held-out clips covering four Turkish
phrases. The command template matcher found 26 correct labels from 31 attempts
with two unusable clips. The published Oxford MultiVSR checkpoint, prompted
with its Turkish language token, obtained usable video for 23 attempts and
zero exact transcriptions. The recordings show vocalized articulation and both
methods read video only. The split uses clip IDs without speaker labels.
[Turkish decoder pilot](results/turkish-multivsr-pilot.json)

## What was measured

- A 7.7-second public White House clip was converted to a video with no audio stream. On an Apple M5, the visual model detected the face in 231/231 frames. Inference ran in 1.6–1.9 seconds after model loading and preprocessing. The speaker originally spoke aloud in this clip.
- For actual silent articulation, the first 20 annotated takes from SoniSpeech silent evaluation session 001 were decoded from video only. The model made 167 word edits over 269 reference words, **62.1% WER**, with one exact sentence and no abstentions. The benchmark uses the dataset's known segment boundaries and one recording session. It does not establish reliability on new speakers, silent webcam segmentation or room conditions. [Result JSON](results/visual-sonispeech.json)
- On the same 20 clips, adding the Lipflow-referenced English RNN language model yielded 69.9% WER. Changing the maximum video dimension from 640 to 1,280 pixels with no extra language model yielded 65.8%. The tool uses the smaller input and no extra language model.
- The first 20 clips from session 009 gave **72.4% WER** (181 edits across 250 words, no exact sentences and no abstentions) using the selected settings. Across both sessions the model made 348 edits over 519 words, **67.1% pooled WER**. These two sessions are not a cross-speaker test. [Second session JSON](results/visual-sonispeech-session-009.json)

Reproduce the true-silent experiment from the repository root:

```sh
PYTHONPATH=. runs/visual/.venv/bin/python scripts/benchmark_visual.py
PYTHONPATH=. runs/visual/.venv/bin/python scripts/benchmark_visual.py --session 009
```

The script fetches the selected video and transcript from Cornell via byte ranges instead of downloading the full 8.55 GB ZIP. The participant video stays in an ignored local directory. The public report contains counts and segment IDs.

### Silent-video adaptation

The research benchmark freezes the pretrained visual encoder and fits only the linear
CTC head using silently articulated examples and their known transcripts. Epoch selection
and beam CTC weight selection use development session 001. The baseline also tries the
same CTC weights on that development session with the frozen head. The 160- and
400-clip runs share test session 016. The 400- and 800-clip runs share test session
018. Training and testing use disjoint prompts from the same participant.

| Silent training clips | Test session | Frozen WER | Adapted WER |
| ---: | --- | ---: | ---: |
| 160 | 013 | 75.8% | 73.0% |
| 160 | 016 | 68.7% | 64.4% |
| 400 | 016 | 68.7% | 62.6% |
| 400 | 018 | 62.8% | 54.0% |
| 800 | 018 | 62.8% | 50.6% |

The frozen model selected its shipping CTC weight on the development set in these
experiments. Each test row uses 20 clips and produced zero exact sentences with the
adapted head. WER counts the minimum number of word insertions, deletions and
substitutions divided by the reference word count. [Adaptation measurements](results/visual-adaptation.json)

```sh
uv pip install --python runs/visual/.venv/bin/python 'sentencepiece==0.2.3'
runs/visual/.venv/bin/python -m scripts.benchmark_visual_adaptation --training-budget 160 --test-session 013
runs/visual/.venv/bin/python -m scripts.benchmark_visual_adaptation --training-budget 160 --test-session 016
runs/visual/.venv/bin/python -m scripts.benchmark_visual_adaptation --training-budget 400 --test-session 016
runs/visual/.venv/bin/python -m scripts.benchmark_visual_adaptation --training-budget 400 --test-session 018
runs/visual/.venv/bin/python -m scripts.benchmark_visual_adaptation --training-budget 800 --test-session 018 \
  --export-head runs/visual-adapt/adapted-ctc.npz
runs/visual/.venv/bin/python -m opensilence.visual --ctc-head runs/visual-adapt/adapted-ctc.npz \
  file phone-video.mp4 --seconds 8
```

The export contains the trained linear layer and beam weight. Runtime loads it locally
on top of the published checkpoint. The measured improvement applies to the enrolled
SoniSpeech participant. The dataset, feature cache and adapted layer stay in the
ignored runs directory.

## Sources and rights

[Auto-AVSR](https://github.com/mpc001/auto_avsr) publishes Apache-2.0 code. The [checkpoint and demo](https://huggingface.co/spaces/mpc001/auto_avsr) come from the authors. Their demo is stated to be for non-commercial purposes, and pretrained model and dataset terms apply separately. We use the weights as a research dependency and do not redistribute them. The preprocessing and decoder runtime comes from the pinned [Lipflow](https://github.com/amywork777/lipflow/tree/6104256b884c6237770ead151295b2fceea12786) source. SoniSpeech is [CC BY-NC 4.0](https://doi.org/10.7298/xjjr-9m85). The White House sample is the [March 12, 2016 weekly address](https://commons.wikimedia.org/wiki/File:2016-03-12_President_Obama%27s_Weekly_Address.webm).

## Role of a headphone

A standard consumer headphone can be used alongside camera dictation. Its normal audio output and microphone streams are separate from the vision model. Certain Apple headphones expose head-motion data through [Core Motion](https://developer.apple.com/documentation/coremotion/cmheadphonemotionmanager), which could be evaluated for deliberate triggers. The API does not expose coherent RF channel measurements or provide a validated signal for arbitrary words. For a separate experiment with a headphone's acoustic path, use the [headphone audio guide](headphone-audio.md).
