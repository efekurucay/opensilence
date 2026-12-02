"""Read complete frequency sweeps from LibreVNA-GUI's JSON TCP stream."""

import itertools
import json
import math
import socket
import time

from .protocol import Header, write_recording


def sweeps(lines, points, channels, clock_ns=time.monotonic_ns):
    if points < 2:
        raise ValueError("configure at least two points")
    values = []
    frequencies = []
    reference = None
    settings = None
    sweep_started = 0

    for line in lines:
        point = json.loads(line)
        index = point["pointNum"]
        if type(index) is not int or index < 0 or index >= points:
            raise ValueError("point index does not match the configured sweep length")
        if index == 0:
            if values:
                raise ValueError("a new sweep interrupted an incomplete sweep")
            sweep_started = clock_ns()
        elif not values and reference is None:
            continue
        if index != len(values):
            raise ValueError("missing or out-of-order sweep point")

        hz = point.get("frequency")
        if type(hz) not in (int, float) or not math.isfinite(hz) or hz < 1:
            raise ValueError("expected a positive VNA frequency in Hz, not zero-span")
        frequency = round(hz)
        if frequencies and frequency <= frequencies[-1]:
            raise ValueError("expected increasing frequencies (disable segmented sweeps)")
        point_settings = (point["dBm"], point["Z0"])
        if not all(type(value) in (float, int) and math.isfinite(value) for value in point_settings):
            raise ValueError("invalid LibreVNA point settings")
        if settings is None:
            settings = point_settings
        if point_settings != settings:
            raise ValueError("VNA source level or impedance changed during capture")
        try:
            sample = [
                point["measurements"][f"{channel}_{component}"]
                for channel in channels
                for component in ("real", "imag")
            ]
        except KeyError as exc:
            raise ValueError(f"LibreVNA stream is missing {exc.args[0]}") from exc
        if any(type(value) not in (float, int) or not math.isfinite(value) for value in sample):
            raise ValueError("non-finite or non-numeric VNA measurement")
        values.append(sample)
        frequencies.append(frequency)
        if len(values) == points:
            if reference is not None and reference != frequencies:
                raise ValueError("frequency grid changed during capture")
            reference = frequencies
            yield sweep_started, frequencies, list(itertools.chain.from_iterable(values)), settings
            values = []
            frequencies = []


def capture(
    path, *, host, port, points, channels, duration, speaker, session, prompt,
    timeout, articulation,
):
    if not math.isfinite(duration) or not math.isfinite(timeout) or min(duration, timeout) <= 0:
        raise ValueError("duration and timeout must be finite and positive")
    with socket.create_connection((host, port), timeout=timeout) as connection:
        with connection.makefile("rb") as stream:
            complete = sweeps(stream, points, channels)
            first = next(complete, None)
            if first is None:
                raise ValueError("stream closed without a complete sweep")
            start, frequencies, _, (power, impedance) = first
            deadline = start + int(duration * 1e9)
            header = Header(
                "librevna", "sweep-iq", channels, frequencies, speaker,
                session, prompt, "host-receive", articulation=articulation,
                source_power_dbm=power, reference_impedance_ohm=impedance,
            )

            def frames():
                for timestamp, _, values, _ in itertools.chain([first], complete):
                    if timestamp >= deadline:
                        return
                    yield timestamp - start, values
                raise ValueError("stream closed before the requested capture duration")

            write_recording(path, header, frames())
