# Silent dictation with a Mac or phone camera

The video mode reads English from visible mouth movements on your computer. The Mac's built-in camera is enough to start. A phone video works as an input file, and an iPhone may appear as an additional Mac camera when [Continuity Camera](https://support.apple.com/en-us/102546) is available. A wired or Bluetooth headset can stay connected for listening. The recognizer does not open its microphone.

## Start

From the repository on an Apple-silicon Mac with [uv](https://docs.astral.sh/uv/), run:

```sh
bash scripts/setup-visual.sh
./scripts/visual-camera.command
```

Setup downloads the published Auto-AVSR visual checkpoint (about 1 GB), checks its SHA-256 and installs a separate Python environment. Run the camera from Terminal and grant camera access if macOS requests it. Press **Space** inside the preview to start, mouth a short English sentence facing the camera, then press **Space** again. The result appears in the preview and terminal. Press **C** to copy the last result on a Mac or **Esc** to quit. The default take limit is eight seconds. The camera retains only the current take in memory and does not write video to disk.

To select a different camera exposed by macOS, run `./scripts/visual-camera.command --device 1`. Indices depend on the OS and attached devices. For any phone, copying a frontal clip to the computer is also supported:

```sh
runs/visual/.venv/bin/python -m opensilence.visual file phone-video.mp4 --start 0 --seconds 8
```

The tool decodes bounded clips on the CPU. It reads only video frames and runs locally after setup. Auto-AVSR uses MediaPipe-aligned mouth crops, a visual sequence encoder and a decoder with beam search. The default runtime uses no separate language-model download. Visible lip motion and good framing matter. The shipped checkpoint is English. Turkish and continuous hands-free segmentation need evaluation and a suitable model.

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

## Sources and rights

[Auto-AVSR](https://github.com/mpc001/auto_avsr) publishes Apache-2.0 code. The [checkpoint and demo](https://huggingface.co/spaces/mpc001/auto_avsr) come from the authors. Their demo is stated to be for non-commercial purposes, and pretrained model and dataset terms apply separately. We use the weights as a research dependency and do not redistribute them. The preprocessing and decoder runtime comes from the pinned [Lipflow](https://github.com/amywork777/lipflow/tree/6104256b884c6237770ead151295b2fceea12786) source. SoniSpeech is [CC BY-NC 4.0](https://doi.org/10.7298/xjjr-9m85). The White House sample is the [March 12, 2016 weekly address](https://commons.wikimedia.org/wiki/File:2016-03-12_President_Obama%27s_Weekly_Address.webm).

## Role of a headphone

A standard consumer headphone can be used alongside camera dictation. Its normal audio output and microphone streams are separate from the vision model. Certain Apple headphones expose head-motion data through [Core Motion](https://developer.apple.com/documentation/coremotion/cmheadphonemotionmanager), which could be evaluated for deliberate triggers. The API does not expose coherent RF channel measurements or provide a validated signal for arbitrary words. For a separate experiment with a headphone's acoustic path, use the [headphone audio guide](headphone-audio.md).
