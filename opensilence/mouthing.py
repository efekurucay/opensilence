"""Load single-participant sEMG mouthing data from the published Somach archive."""

import csv
import io
import re
from collections import defaultdict
from zipfile import ZipFile

import numpy as np

from .protocol import Header, Recording
from .recognition import evaluate_commands

MEMBER = re.compile(
    r"[^/]+/data/(studyA_3phase|studyB_5phase)/Phase_3_Mouthing/"
    r"(UP|DOWN|LEFT|RIGHT|SILENCE|NOISE)_(\d{3})_\d{8}_\d{6}\.csv"
)
LABELS = {"UP", "DOWN", "LEFT", "RIGHT", "SILENCE", "NOISE"}


def read_example(archive, name, study, label):
    with archive.open(name) as entry, io.TextIOWrapper(entry, encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(row["Phase"] != "Phase_3_Mouthing" or row["Label"] != label for row in rows):
        raise ValueError(f"{name}: unexpected articulation or label")
    values = np.array([[int(row["CH1"]), int(row["CH2"])] for row in rows], dtype=np.float32)
    times = np.array([int(row["Timestamp"]) for row in rows], dtype=np.int64)
    if len(times) < 20 or np.any(np.diff(times) <= 0):
        raise ValueError(f"{name}: invalid timestamps")
    if np.any((values < 0) | (values > 4095)):
        raise ValueError(f"{name}: invalid ADC values")
    windows = len(values) // 10
    blocks = values[:windows * 10].reshape(windows, 10, 2)
    activity = np.mean(np.abs(blocks - np.median(blocks, axis=1, keepdims=True)), axis=1)
    header = Header(
        f"somach-{study}", "features", ["CH1-envelope", "CH2-envelope"], [],
        "participant", study, label, "dataset", 25, "silent" if label not in {"SILENCE", "NOISE"}
        else "control",
    )
    return Recording(header, (times[:windows * 10:10] - times[0]) * 1_000_000, activity)


def benchmark_archive(path):
    studies = defaultdict(dict)
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            match = MEMBER.fullmatch(name)
            if match:
                study, label, repetition = match.groups()
                key = label, int(repetition)
                if key in studies[study]:
                    raise ValueError(f"duplicate mouthing take: {name}")
                studies[study][key] = read_example(archive, name, study, label)
    if set(studies) != {"studyA_3phase", "studyB_5phase"}:
        raise ValueError("expected both mouthing studies in the Somach dataset ZIP")
    reports = {}
    expected = {(label, index) for label in LABELS for index in range(1, 51)}
    for study, examples in sorted(studies.items()):
        if set(examples) != expected:
            raise ValueError(f"{study}: incomplete mouthing phase")
        train = [recording for (_, rep), recording in examples.items() if rep <= 35]
        test = [recording for (_, rep), recording in examples.items() if rep > 35]
        reports[study] = evaluate_commands(train, test, split_by=None)
    return {"dataset": "Somach facial sEMG", "articulation": "mouthing and controls",
            "participants": 1, "used_input": "sEMG only", "studies": reports}
