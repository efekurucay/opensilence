# RF bench and hardware requirements

The first physical milestone is a repeatable motion-sensitive RF measurement in a cabled, shielded fixture. A lab VNA characterizes the channel and timing before a wearable PCB is designed.

Existing headphones can also be used for a separate [acoustic experiment](headphone-audio.md).
For the wiring, LibreVNA settings and commands from capture through prediction, use the [build guide](build.md).

## What Tacit disclosed

Tacit describes a radio sensor in each ear cup. Co-founder Guy Wilson says the initial
prototype used a benchtop VNA and that a later prototype fit frequency-sweeping electronics
inside an ear cup. The company describes antenna coupling and sweep speed as engineering
constraints. [Tacit technology](https://www.tacit.ai/technology) · [Tacit founder's technical account](https://www.tacit.ai/journal/chasing-silent-speech)

One example in US12198698B2 describes 51 frequencies across 500 MHz to 1.5 GHz and
cross-head transmission measured as S21. Figure 29 describes a separate 101-point trace
with a 4 ms time step. These are disclosed examples. The shipping device's frequency grid
and acquisition rate are unconfirmed. [US12198698B2](https://patents.google.com/patent/US12198698B2/en)

OpenSilence's stock Mac acoustic bench measures amplitude and phase through its speaker
and microphone at audio frequencies. The RF bench records complex transmission data
from a separate instrument. [Acoustic bench](fusion.md)

## Bill of materials for the bench

| Item | Decision or measurement it supports |
| --- | --- |
| Two-port VNA plus host software | LibreVNA is the reference candidate because its hardware, firmware and GUI are public and VNA data can be streamed by TCP. Check frame rate at the exact point count, IF bandwidth and averaging settings you plan to use. |
| Two phase-stable 50 Ω coax leads and compatible adapters | Use cables and connectors rated for the sweep band. Secure the cables to the fixture so cable motion can be measured as its own control. |
| Compatible calibration kit, 50 Ω terminations, thru and fixed attenuator | Put the calibration reference plane at the intended fixture connection. Verify magnitude, stability and repeatability with a known load and transmission path. |
| Shielded fixture, repeatable mounts and a movable dielectric test piece | Build a stable demonstrator with marked rest and displacement positions. Record empty-fixture and repeated-placement controls. |
| Two lab antennas or a purpose-built coupling fixture | Only needed once the cabled controls pass. Mounts should constrain distance, orientation and cable strain. Screen candidate antennas against the actual load or a suitable phantom. |
| Host computer and fixture log | The CLI records complete sweeps and timing. Log instrument settings, calibration, fixture geometry and every deliberate change. |

[LibreVNA source and documentation](https://github.com/jankae/LibreVNA) · [LibreVNA JSON streamer implementation](https://github.com/jankae/LibreVNA/blob/master/Software/PC_Application/LibreVNA-GUI/streamingserver.cpp) · [NanoVNA V2 manual](https://nanorfe.org/nanovna-v2-user-manual.html)

## Measurement sequence

1. **Establish a cabled baseline.** Use a thru or a known fixed attenuator. Disable segmented sweeps and zero-span, configure a fixed source power and collect full sweeps for at least 30 seconds. Inspect observed rate, p95 and maximum interval. Repeat once without touching the setup and once with deliberate cable movement, using separate take labels.
2. **Check sensitivity with a fixture.** Use repeatable positions for the dielectric test piece. Record at least three independent fixture reassemblies. Randomize action order and include no-motion takes. Keep the TX/RX settings fixed and log all assembly changes. Compare the shift between positions to within-position variation and the cable-motion control.
3. **Measure before increasing sweep complexity.** Compare narrower and broader grids using fixed measurement conditions. Report effective sweeps per second, p95 interval and distinguishability for every setting. A provisional engineering target is at least 50 complete sweeps per second with p95 interval at or below 30 ms. This is a project target, subject to measurements. Host receipt timestamps cannot by themselves establish true RF dwell or latency.
4. **Repeat measurements before selecting a wearable architecture.** A stable control and results above the control baseline justify characterizing a smaller RF front end. Candidate functions are a coherent source/reference, receive path with coherent I/Q, shielding, a sample clock, power and thermal measurement, and telemetry to a host. Choose the actual band, RX bandwidth, channel count, link budget and mechanical design from the bench results.

The software is exercised with a protocol fixture. LibreVNA throughput, frequency grid, sensitivity for speech and head-mounted performance require physical measurements. NanoVNA can be useful for static characterization, and its support for S21 alone leaves the real-time sweep requirement unresolved. This guide covers a shielded bench setup. A body-worn prototype needs separate antenna, exposure, EMC and electrical review for the actual implementation. See [the evaluation and collection procedure](validation.md).

`uv run opensilence bench-compare captures/rest.jsonl captures/position-b.jsonl` reports the median magnitude shift and baseline median absolute deviation in dB for each frequency and channel. Apply it to repeated rest takes and cable-motion takes as well as target positions. The result describes those two takes. Use repeat assemblies before choosing channels.

## Prototype acceptance evidence

Publish raw control traces approved for distribution, instrument metadata, observed timing, and results grouped by reassembly. Then report command confusion and false activations on no-speech controls. Record where the evidence came from using the `articulation` field. A wearable claim needs genuinely silent recordings captured with the relevant device and held-out sessions and people.
