# OpenSilence recording protocol

`opensilence/1` is a UTF-8 newline-delimited JSON format for finite, labelled sensor takes. It can be stored as `.jsonl` or carried over a stream with the same framing. Each file represents one take, with one header, at least two measurement frames and one final count record.

```jsonl
{"protocol":"opensilence/1","source":"librevna","kind":"sweep-iq","channels":["S21"],"frequencies_hz":[500000000,520000000],"speaker":"p01","session":"bench-a","prompt":"stationary","timebase":"host-receive","articulation":"control","source_power_dbm":-10,"reference_impedance_ohm":50}
{"seq":0,"t_ns":0,"values":[0.03,-0.01,0.05,0.01]}
{"seq":1,"t_ns":10000000,"values":[0.031,-0.01,0.049,0.011]}
{"end":2}
```

## Header

| Field | Meaning |
| --- | --- |
| `protocol` | Literal protocol identifier, `opensilence/1`. |
| `source` | Nonempty identifier for the hardware or dataset profile. Use a different identifier when electrical configuration or feature semantics change. |
| `kind` | `sweep-iq` for complex frequency-domain data, or `features` for named scalar features. |
| `channels` | Unique ordered channel names. With `sweep-iq`, use VNA channel names such as `S21`. With `features`, use names with a documented interpretation and unit. |
| `frequencies_hz` | Strictly increasing integer Hz values for a sweep. Empty for feature frames. |
| `speaker`, `session` | Pseudonymous participant ID and session ID. An independent session includes a fresh attachment or fit. Use the pair as the session key. |
| `prompt` | Ground-truth command or transcript for a labelled take. Bench captures may use the action name. Interactive inference ignores this field. |
| `timebase` | `device`, `host-receive`, `dataset` or `synthetic`. Use `dataset` for reconstructed or corpus timing and document its provenance. |
| `articulation` | `silent`, `vocalized`, `control`, `synthetic` or `unspecified`. Defaults to `unspecified`. |
| `rate_hz` | Optional nominal frame rate. The actual frame intervals come from timestamps. |
| `source_power_dbm`, `reference_impedance_ohm` | Optional VNA settings reported by the instrument. The source setting does not describe radiated power or exposure. |

## Frames

Sequence numbers start at zero and increment by one. Timestamps are strictly increasing nonnegative integer nanoseconds, relative to a local clock or the start of a take. Their origin is arbitrary. For LibreVNA, the timestamp marks host receipt of the first point in each complete sweep. Timestamp differences can include socket buffering and scheduler jitter. The current adapter accepts a fixed, increasing frequency grid and rejects missing points within a sweep and mid-take setting changes.

For `sweep-iq`, flatten measurements by frequency, then channel, then real and imaginary component. Values are linear normalized complex ratios. For two frequencies and two channels, the order is:

```text
f0/ch0/I, f0/ch0/Q, f0/ch1/I, f0/ch1/Q,
f1/ch0/I, f1/ch0/Q, f1/ch1/I, f1/ch1/Q
```

For `features`, provide one finite scalar per named channel. All stored samples must remain finite after conversion to float32. Use a new take if the channel order or frequency grid changes. Finish with `{"end": N}`, where `N` is the frame count. A reader treats a missing final count, extra records or sequence gaps as invalid. A producer should close the stream after the count.

The LibreVNA adapter rounds the instrument's numeric frequency to the nearest integer Hz for storage, then validates the resulting grid.

## Interoperability

`opensilence inspect` checks the layout and reports timing. `opensilence replay` validates a saved take and writes its records to stdout without enforcing wall-clock timing. The command and CTC baselines require identical source, kind, channels, grid and RF settings across compatible recordings. Archive readers can supply these same records in memory to avoid duplicating a large dataset.

For a custom USB, BLE or sensor adapter, document framing, timestamp origin, gain calibration, feature units, and what sequence gaps mean. Keep instrument control endpoints local. Store capture notes separately, including instrument and firmware version, calibration reference plane, antenna position and fixture identifier. Use participant IDs in public artifacts only where the underlying consent permits sharing.
