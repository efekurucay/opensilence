# Build and test an OpenSilence prototype

If you have a laptop or phone camera and want to try dictation with the hardware you already own, use the [video-only guide](visual.md).

Start with the software rehearsal, then collect real bench data. The RF target is a wearable sensor that can decode silent articulation. The build below reaches a programmable bench instrument and a bounded command recognizer. The wearable RF board, antenna geometry, enclosure, continuous capture, and training corpus need their own design and physical validation.

## 1. Rehearse the full software path

```sh
git clone https://github.com/efekurucay/opensilence.git
cd opensilence
uv sync --locked
uv run opensilence demo runs/rehearsal
uv run opensilence command-fit runs/rehearsal/train runs/rehearsal/commands.npz
uv run opensilence command-predict runs/rehearsal/commands.npz runs/rehearsal/test/d-open-0.jsonl
```

The last command should return the label `open`. The generated recordings and resulting model are synthetic. This verifies how the CLI, recording schema, feature pipeline and model fit together.

## 2. Wire the cabled reference

Use the [bench bill of materials](hardware.md). For the first capture, connect the two VNA ports through cables and a known thru or fixed attenuator. The cable ends are the calibration reference planes.

```text
Laptop ── USB ── LibreVNA
                  Port 1 ── coax ── thru or known attenuator ── coax ── Port 2
```

1. Start LibreVNA-GUI, choose VNA mode and connect the device. Select a standard frequency sweep with a fixed source level. Start with a modest point count, such as 51, inside the calibrated range of the cables and standards. Use the same sweep settings throughout a dataset.
2. Apply a two-port calibration using the kit procedure and check the measured `S21` against the expected response of the thru or attenuator. Save the setup and calibration. Use another known attenuator or setting as an independent check if available.
3. In **Window → Preferences → Streaming Servers**, enable **VNA calibrated data** and note its configured port. This is a JSON data port distinct from the SCPI command port. The stream emits data only while calibration is enabled. Keep the instrument and its streaming service on the local machine or a trusted network.
4. Capture a rest take, then repeat without touching the fixture. Replace the example port with the port set in the GUI.

```sh
mkdir -p captures/bench
uv run opensilence capture-librevna captures/bench/rest.jsonl \
  --port 19543 --points 51 --channel S21 --duration 30 \
  --speaker fixture --session assembly-a --prompt rest --articulation control
uv run opensilence inspect captures/bench/rest.jsonl
```

First resolve missing sweeps, high jitter, clipping on the instrument or unexpected calibration results. Record the frequency grid, point count, source level, IF bandwidth, averaging, calibration and cable routing. The protocol stores sweep timestamps at host reception, so these are timing estimates for the delivered data.

[LibreVNA programming guide, Streaming data](https://github.com/jankae/LibreVNA/blob/master/Documentation/UserManual/ProgrammingGuide.tex) · [Recording format](protocol.md)

## 3. Measure repeatable motion

Use a shielded fixture and repeatable mount for the dielectric test piece. Replace the thru with the shielded test fixture. A two-port fixture with separate transmitting and receiving sensors accepts the Port 1 and Port 2 cable ends respectively. Keep the same reference plane for comparisons. Capture stationary, changed-position and cable-motion controls as separate takes. Repeat across independent reassemblies. Compare the position change against rest-to-rest and cable motion before selecting channels.

```sh
uv run opensilence bench-compare captures/bench/rest.jsonl captures/bench/position-b.jsonl
```

The [TU Dresden headset paper](https://www.isca-archive.org/interspeech_2022/aminidigehsara22_interspeech.html) and its [printable supplemental files](https://www.vocaltractlab.de/index.php?page=birkholz-supplements) are references for repeatable mounting. They use their own antenna geometry. Evaluation of the actual antenna, fit and body-worn RF exposure belongs to the wearable hardware stage.

## 4. Train, evaluate and predict on recorded commands

After instrument and mounting validation, record the [silent RF corpus](validation.md#collect-the-first-silent-rf-corpus). Start with separate, manually bounded takes. Put training and test takes in separate directories. Use new sessions or speakers for the test split. Keep rest and nuisance motion as recorded controls, and use real labels for training and scoring.

```sh
uv run opensilence benchmark captures/train captures/test --split-by session
uv run opensilence command-fit captures/train captures/commands.npz
uv run opensilence command-predict captures/commands.npz captures/inference/take.jsonl
```

For an inference take, set the capture prompt to `unknown`. Prediction consumes the signal and the layout. The distance is model-specific and is not a calibrated confidence score. The command model always chooses a trained label, including for motion it has never seen. Validate a rejection or activation mechanism before using it for actions.

## 5. Evidence needed for wearable dictation

A body-worn prototype needs a characterized RF front end and repeatable antenna mounting. A command demo needs measured silent RF recordings, refitting tests and nuisance controls. Open-vocabulary dictation additionally needs a sentence corpus, a streaming activity detector and decoder, and an evaluation against held-out users and prompts. The [current tested results](validation.md) describe what has been measured so far.
