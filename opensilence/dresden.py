"""Read the original TU Dresden RF corpus ZIP without extracting its files."""

import re
import struct
from zipfile import ZipFile

import numpy as np

from .protocol import Header, Recording
from .recognition import evaluate_commands

MEMBER = re.compile(
    r"corpus/(S\d+)/(SES\d+)/radarData/(\1_\2_CL\d+_REP\d+)\.bin"
)


def parse_sweep(data):
    stamp_width, = struct.unpack_from("<I", data)
    offset = 4 + stamp_width
    spectra = data[offset]
    offset += 1
    indices = data[offset:offset + spectra]
    offset += spectra
    points, frames, start, end = struct.unpack_from("<4I", data, offset)
    offset += 16
    if not (2 <= points <= 256 and frames >= 2 and end - start + 1 == frames):
        raise ValueError("unexpected Dresden radar dimensions")
    selected = [indices.index(2), indices.index(8)]
    frequencies = np.frombuffer(data, dtype="<i4", count=points, offset=offset)
    offset += 4 * points * 4 + frames * 2
    if len(data) != offset + frames * 256 * spectra * 2 * 4:
        raise ValueError("incorrect Dresden radar payload length")
    values = np.frombuffer(data, dtype="<f4", offset=offset).reshape(frames, 256, spectra, 2)
    # A fixed subset of the measured frequencies bounds the memory used by the benchmark.
    grid = np.linspace(0, points - 1, min(points, 32), dtype=int)
    values = values[:, grid][:, :, selected, :].reshape(frames, -1).copy()
    if not np.isfinite(values).all():
        raise ValueError("non-finite Dresden radar measurements")
    return [int(frequencies[index]) * 1000 for index in grid], values


def read_corpus(path):
    recordings = []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            match = MEMBER.fullmatch(name)
            if not match:
                continue
            speaker, session, stem = match.groups()
            label = archive.read(f"corpus/{speaker}/{session}/labels/{stem}.txt")
            try:
                frequencies, values = parse_sweep(archive.read(name))
            except (IndexError, struct.error, ValueError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
            header = Header("dresden-vocalized", "sweep-iq", ["S12", "S32"], frequencies,
                            speaker, session, label.decode("utf-8").strip(), "dataset", 100.0,
                            "vocalized")
            header.validate()
            times_ns = np.arange(len(values), dtype=np.int64) * 10_000_000
            recordings.append(Recording(header, times_ns, values))
    return recordings


def benchmark_archive(path, split_by):
    recordings = read_corpus(path)
    speakers = sorted({recording.header.speaker for recording in recordings})
    if speakers != ["S001", "S002"] or len(recordings) != 3000:
        raise ValueError("expected the original Dresden archive with 3,000 radar recordings")
    reports = []
    for speaker in speakers:
        test = [r for r in recordings if r.header.speaker == speaker
                and (split_by == "speaker" or r.header.session == "SES03")]
        train = [r for r in recordings if
                 (r.header.speaker != speaker if split_by == "speaker"
                  else r.header.speaker == speaker and r.header.session in {"SES01", "SES02"})]
        report = evaluate_commands(train, test, split_by)
        report["held_out_speaker"] = speaker
        if split_by == "session":
            report["held_out_session"] = "SES03"
        reports.append(report)
    return {
        "dataset": "TU Dresden 2022 command-word corpus",
        "articulation": "vocalized",
        "used_input": "RF only",
        "split_by": split_by,
        "mean_accuracy": float(np.mean([report["accuracy"] for report in reports])),
        "folds": reports,
    }
