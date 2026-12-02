"""OpenSilence recording format and RF/dense frame validation."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Header:
    source: str
    kind: str
    channels: list[str]
    frequencies_hz: list[int]
    speaker: str
    session: str
    prompt: str
    timebase: str
    rate_hz: float | None = None
    articulation: str = "unspecified"
    source_power_dbm: float | None = None
    reference_impedance_ohm: float | None = None
    protocol: str = "opensilence/1"

    def validate(self):
        if self.protocol != "opensilence/1":
            raise ValueError("unsupported protocol")
        if self.kind not in {"sweep-iq", "features"} or self.timebase not in {
            "device", "host-receive", "dataset", "synthetic"
        }:
            raise ValueError("unknown frame kind or timebase")
        if self.articulation not in {"silent", "vocalized", "control", "synthetic", "unspecified"}:
            raise ValueError("unknown articulation")
        for value in [self.source, self.speaker, self.session, self.prompt]:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("source, speaker, session, and prompt must be nonempty")
        if (
            not isinstance(self.channels, list)
            or not self.channels
            or any(not isinstance(name, str) or not name for name in self.channels)
            or len(set(self.channels)) != len(self.channels)
        ):
            raise ValueError("channels must be distinct names")
        frequencies = self.frequencies_hz
        if not isinstance(frequencies, list):
            raise ValueError("frequencies_hz must be an array")
        if self.kind == "sweep-iq":
            if not frequencies or any(type(f) is not int or f <= 0 for f in frequencies):
                raise ValueError("RF frequencies must be positive integer Hz")
            if sorted(set(frequencies)) != frequencies:
                raise ValueError("RF frequencies must be strictly increasing")
        elif frequencies:
            raise ValueError("feature frames have no RF sweep grid")
        if self.rate_hz is not None and (
            type(self.rate_hz) not in (int, float)
            or not math.isfinite(self.rate_hz)
            or self.rate_hz <= 0
        ):
            raise ValueError("rate_hz must be finite and positive")
        for setting in (self.source_power_dbm, self.reference_impedance_ohm):
            if setting is not None and (
                self.kind != "sweep-iq" or type(setting) not in (int, float)
                or not math.isfinite(setting)
            ):
                raise ValueError("invalid RF settings")
        if self.reference_impedance_ohm is not None and self.reference_impedance_ohm <= 0:
            raise ValueError("reference_impedance_ohm must be positive")

    @property
    def width(self):
        if self.kind == "sweep-iq":
            return len(self.channels) * len(self.frequencies_hz) * 2
        return len(self.channels)

    @property
    def layout(self):
        return (self.source, self.kind, tuple(self.channels), tuple(self.frequencies_hz),
                self.source_power_dbm, self.reference_impedance_ohm)


@dataclass(frozen=True)
class Recording:
    header: Header
    timestamps_ns: np.ndarray
    values: np.ndarray


def _frames(header, frames):
    previous_time = -1
    for seq, (time_ns, values) in enumerate(frames):
        if type(time_ns) is not int or not previous_time < time_ns <= np.iinfo(np.int64).max:
            raise ValueError(f"frame {seq}: timestamps must be increasing nonnegative int64 ns")
        data = np.asarray(values, dtype=np.float32)
        if data.shape != (header.width,) or not np.isfinite(data).all():
            raise ValueError(f"frame {seq}: expected {header.width} finite values")
        yield {"seq": seq, "t_ns": time_ns, "values": data.tolist()}
        previous_time = time_ns


def write_recording(path, header, frames):
    """Create a recording exclusively and remove it if recording fails."""
    header.validate()
    path = Path(path)
    with path.open("x", encoding="utf-8") as output:
        try:
            output.write(json.dumps(asdict(header), ensure_ascii=False) + "\n")
            count = 0
            for frame in _frames(header, frames):
                output.write(json.dumps(frame, separators=(",", ":")) + "\n")
                count += 1
            if count < 2:
                raise ValueError("a recording needs at least two frames")
            output.write(json.dumps({"end": count}) + "\n")
        except BaseException:
            output.close()
            path.unlink()
            raise


def read_recording(path):
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as stream:
            header = Header(**json.loads(stream.readline()))
            header.validate()

            def pairs():
                for seq, line in enumerate(stream):
                    row = json.loads(line)
                    if "end" in row:
                        if type(row["end"]) is not int or row != {"end": seq} or stream.readline():
                            raise ValueError("invalid end record")
                        return
                    if type(row["seq"]) is not int or row["seq"] != seq:
                        raise ValueError(f"frame {seq}: unexpected sequence number")
                    yield row["t_ns"], row["values"]
                raise ValueError("missing end record")

            rows = list(_frames(header, pairs()))
            if len(rows) < 2:
                raise ValueError("recording needs at least two frames")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return Recording(
        header,
        np.array([row["t_ns"] for row in rows], dtype=np.int64),
        np.array([row["values"] for row in rows], dtype=np.float32),
    )


def inspect_recording(recording):
    intervals = np.diff(recording.timestamps_ns) / 1e9
    return {
        "source": recording.header.source,
        "kind": recording.header.kind,
        "timebase": recording.header.timebase,
        "articulation": recording.header.articulation,
        "frames": len(recording.values),
        "dimensions": recording.header.width,
        "duration_s": float(intervals.sum()),
        "observed_rate_hz": float(len(intervals) / intervals.sum()),
        "median_interval_ms": float(np.median(intervals) * 1000),
        "p95_interval_ms": float(np.quantile(intervals, 0.95) * 1000),
        "max_interval_ms": float(intervals.max() * 1000),
    }


def sweep_magnitude_db(values):
    pairs = values.astype(np.float64).reshape(len(values), -1, 2)
    return 20 * np.log10(np.maximum(np.hypot(pairs[..., 0], pairs[..., 1]), 1e-12))


def compare_sweeps(reference, changed):
    """Compare controlled RF positions without normalizing away the static offset."""
    header = reference.header
    if header.kind != "sweep-iq" or header.layout != changed.header.layout:
        raise ValueError("bench comparison requires matching RF sweep layouts")
    if header.articulation != "control" or changed.header.articulation != "control":
        raise ValueError("bench comparison requires two control takes")

    baseline = sweep_magnitude_db(reference.values)
    test = sweep_magnitude_db(changed.values)
    center = np.median(baseline, axis=0)
    shift = np.median(test, axis=0) - center
    deviation = np.median(np.abs(baseline - center), axis=0)
    return [
        {"frequency_hz": frequency, "channel": channel,
         "median_shift_db": float(delta), "reference_mad_db": float(noise)}
        for (frequency, channel), delta, noise in zip(
            ((f, c) for f in header.frequencies_hz for c in header.channels),
            shift, deviation, strict=True,
        )
    ]
