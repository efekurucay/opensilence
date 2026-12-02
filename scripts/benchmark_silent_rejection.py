"""Reproduce open-set rejection tests on physically silent TaL80 lip videos.

After setting up the visual runtime and installing sentencepiece in it, run
runs/visual/.venv/bin/python -m scripts.benchmark_silent_rejection --encoder-device mps --download
to fetch the required metadata and clips and print the aggregate report.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

from opensilence.personal import banded_trajectory_distances
from opensilence.visual import VisualReader
from scripts.benchmark_silent_camera import assets, cross_speaker_plan, features, labels

SUPPORT = ("13fs", "14fe", "15fe")
CALIBRATION = ("16fe", "17ms", "18fo", "19fs", "20fs", "21me")
HOLD = ("22me", "23ms", "24fe", "25fs", "26fs", "27fs", "28ms", "29me", "30me", "31ms", "32fe", "33me", "34fe")
BANKS = ("one_example", "multi_min", "multi_mean")
GATES = ("distance", "runner_up_ratio", "runner_up_gap", "unregistered_ratio")


@dataclass(frozen=True)
class Observation:
    registered: bool
    correct: bool
    gate_values: dict | None


def metadata(root, speaker, *, download):
    return labels(assets(root, "TaL80", speaker, "txt", download=download))


def load(visual, root, speaker, prompts, *, download):
    return features(visual, root, "TaL80", speaker, prompts, download=download)


def support_bank(visual, root, *, download):
    plan, _, shared = cross_speaker_plan(root, download=download)
    known, unknown = {}, []
    for speaker, prompts in plan.items():
        for key, feature in load(visual, root, speaker, prompts, download=download).items():
            known[key] = [feature]
    for speaker in SUPPORT:
        full = metadata(root, speaker, download=download)
        extras = [key for key in full if key not in known][:3]
        if len(extras) != 3:
            raise ValueError(f"{speaker} needs three disjoint control takes")
        prompts = {key: full[key] for key in shared + extras}
        for key, feature in load(visual, root, speaker, prompts, download=download).items():
            if key in known:
                known[key].append(feature)
            else:
                unknown.append(feature)
    if len(known) != 20 or len(unknown) != 9 or any(len(known[key]) != 4 for key in shared):
        raise ValueError("Expected complete enrollment for all 20 labels and nine control takes")
    return known, unknown, shared


def predictions(known, unknown, query, registered, label):
    templates = [*unknown, *(item for items in known.values() for item in items)]
    distances = banded_trajectory_distances(np.stack(templates), query, 7)
    controls = float(np.min(distances[:len(unknown)]))
    boundaries = np.cumsum([len(items) for items in known.values()])[:-1]
    contestant = dict(zip(known, np.split(distances[len(unknown):], boundaries), strict=True))
    ways = {
        "one_example": lambda values: values[0],
        "multi_min": np.min,
        "multi_mean": np.mean,
    }
    result = {}
    for bank, method in ways.items():
        ordered = sorted((float(method(values)), key) for key, values in contestant.items())
        (best, candidate), (second, _) = ordered[:2]
        result[bank] = Observation(registered, candidate == label, {
            "distance": best,
            "runner_up_ratio": best / max(second, 1e-12),
            "runner_up_gap": best - second,
            "unregistered_ratio": best / max(controls, 1e-12),
        })
    return result


def panel(visual, root, known, unknown, shared, speakers, *, download):
    bank_observations = {bank: {} for bank in BANKS}
    for speaker in speakers:
        prompts = metadata(root, speaker, download=download)
        if len(prompts) != 17 or len(set(prompts) & set(known)) != len(shared):
            raise ValueError(f"{speaker} has the wrong number of registered or unrelated prompts")
        samples = load(visual, root, speaker, prompts, download=download)
        for bank in BANKS:
            bank_observations[bank][speaker] = []
        for label in prompts:
            registered = label in shared
            scores = (predictions(known, unknown, samples[label], registered, label)
                      if label in samples else dict.fromkeys(BANKS, Observation(registered, False, None)))
            for bank, row in scores.items():
                bank_observations[bank][speaker].append(row)
    return bank_observations


def totals(rows, gate, cutoff):
    metrics = Counter(registered_takes=0, unregistered_takes=0, top1=0, correct_accepted=0,
                      incorrect_registered_accepted=0, unregistered_accepted=0, unusable_takes=0)
    for row in rows:
        metrics["registered_takes" if row.registered else "unregistered_takes"] += 1
        metrics["top1"] += row.correct
        if row.gate_values is None:
            metrics["unusable_takes"] += 1
            continue
        if row.gate_values[gate] <= cutoff:
            if row.registered:
                metrics["correct_accepted" if row.correct else "incorrect_registered_accepted"] += 1
            else:
                metrics["unregistered_accepted"] += 1
    return dict(metrics)


def all_rows(speakers):
    return [row for index in speakers.values() for row in index]


def calibrate(rows, gate, target):
    values = sorted({row.gate_values[gate] for row in rows if row.gate_values is not None})
    selected = values[0] - 1
    result = totals(rows, gate, selected)
    for threshold in values:
        metrics = totals(rows, gate, threshold)
        if metrics["unregistered_accepted"] > int(target * metrics["unregistered_takes"]):
            continue
        if objective(metrics) > objective(result):
            selected, result = threshold, metrics
    return selected, result


def objective(metrics):
    return (metrics["correct_accepted"], -metrics["incorrect_registered_accepted"],
            -metrics["unregistered_accepted"], metrics["top1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=Path("runs/silent-camera"), type=Path)
    parser.add_argument("--runtime", default=Path("runs/visual"), type=Path)
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    root = args.data_dir
    visual = VisualReader(args.runtime, beam=1, encoder_device=args.encoder_device)
    import torch
    torch.set_num_threads(1)
    visual.cv.setNumThreads(1)
    known, unknown, shared = support_bank(visual, root, download=args.download)
    calibration = panel(visual, root, known, unknown, shared, CALIBRATION, download=args.download)
    result = {
        "dataset": "TaL80",
        "source": "https://ultrasuite.github.io/data/tal_corpus/",
        "input": "Physically silent, prerecorded lower-face videos with supplied boundaries.",
        "encoder": {"model": "Auto-AVSR LRS3_V_WER19.1", "device": args.encoder_device},
        "classification": "20-label DTW with band 7. Eight labels have held-out registered takes.",
        "gates": {
            "distance": "DTW distance to the best registered label.",
            "runner_up_ratio": "Best registered distance divided by the runner-up registered distance.",
            "runner_up_gap": "Best registered distance minus the runner-up registered distance.",
            "unregistered_ratio": "Best registered distance divided by the nearest of nine unrelated control examples.",
        },
        "selection": "Choose using calibration speakers only. Within each false-accept budget, maximize correct accepts, then minimize wrong registered accepts, then minimize unrelated accepts, then maximize ungated top-1.",
        "initial_enrollment_speakers": ["01fi", "02fe"],
        "additional_enrollment_and_control_speakers": list(SUPPORT),
        "calibration_speakers": list(CALIBRATION),
        "holdout_speakers": list(HOLD),
        "registered_classes": len(known),
        "held_out_registered_classes": len(shared),
        "number_support_examples_by_label": dict(sorted(Counter(len(items) for items in known.values()).items())),
        "control_templates": len(unknown),
        "targets": {},
    }
    for target in (0.05, 0.15):
        candidates = {}
        for bank, speakers in calibration.items():
            for gate in GATES:
                cutoff, metrics = calibrate(all_rows(speakers), gate, target)
                candidates[f"{bank}/{gate}"] = {"cutoff": cutoff, "metrics": metrics}
        winner = max(candidates, key=lambda name: objective(candidates[name]["metrics"]))
        result["targets"][str(target)] = {"selected": winner, "calibration": candidates}
        print(f"Calibration {target} selected {winner}", file=sys.stderr, flush=True)
    if not args.calibration_only:
        hold = panel(visual, root, known, unknown, shared, HOLD, download=args.download)
        for entry in result["targets"].values():
            entry["holdout"] = {}
            for name in entry["calibration"]:
                bank, gate = name.split("/")
                cutoff = entry["calibration"][name]["cutoff"]
                summary = {"total": totals(all_rows(hold[bank]), gate, cutoff)}
                if name == entry["selected"]:
                    summary["per_speaker"] = {speaker: totals(rows, gate, cutoff) for speaker, rows in hold[bank].items()}
                entry["holdout"][name] = summary
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
