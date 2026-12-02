"""Compare rejection rules for two taught commands in the TaL80 silent corpus."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from opensilence.personal import PersonalCommands, banded_trajectory_distances
from opensilence.visual import VisualReader
from scripts.benchmark_silent_rejection import CALIBRATION, load, metadata, support_bank

HOLDOUT = ("51fe", "52fs", "53fe", "54mn", "55fs", "56me", "57ms", "58fs",
           "59fe", "60ms", "61fs", "62me", "63me")
AUDIT = ("65ms", "66fs", "67fe", "68fs", "69fs", "70ms", "71fi", "72fe", "73fe",
         "74ms", "75fe", "76fe", "77ms", "78ms", "79fe", "80me", "81ms")
CONTROLS = {"three_balanced": [0, 3, 6], "three_single_speaker": [0, 1, 2], "nine": list(range(9))}
RULES = ("distance", "runner_up_ratio", *CONTROLS)
RISK = 0.05


def panel(visual, directory, speakers, model, templates, shared, *, download):
    pairs = list(combinations(range(len(shared)), 2))
    rows = {}
    for speaker in speakers:
        prompts = metadata(directory, speaker, download=download)
        if len(prompts) != 17 or not set(shared) <= set(prompts):
            raise ValueError(f"{speaker} requires 17 silent prompts including all eight shared labels")
        samples = load(visual, directory, speaker, prompts, download=download)
        if samples.keys() != prompts.keys():
            raise ValueError(f"Missing trajectories for {speaker}")
        cases = []
        for label, query in samples.items():
            distances = banded_trajectory_distances(templates, query, 7)
            scores = distances[9:].reshape(len(shared), 3).min(axis=1)
            control_scores = [max(float(distances[indices].min()), 1e-12)
                              for indices in CONTROLS.values()]
            shift = model.distances(query)
            for i, j in pairs:
                a, b = scores[i], scores[j]
                winner = shared[i] if a < b else shared[j]
                shifted = shared[i] if shift[i] < shift[j] else shared[j]
                kind = 0 if label in (shared[i], shared[j]) else 1 if label in shared else 2
                best = min(a, b)
                candidate = (float(best), best / max(a, b, 1e-12), *(best / d for d in control_scores))
                cases.append((kind, a != b and winner == label, shift[i] != shift[j] and shifted == label,
                              a != b, *candidate))
        rows[speaker] = np.asarray(cases)
        print(f"{speaker}: {len(samples)} clips", file=sys.stderr, flush=True)
    return rows


def classify(data, rule=None, cutoff=None):
    registered = data[:, 0] == 0
    shared_unknown = data[:, 0] == 1
    other_unknown = data[:, 0] == 2
    correct = data[:, 1].astype(bool)
    accepted = data[:, 3].astype(bool)
    if rule is not None:
        accepted &= data[:, 4 + RULES.index(rule)] <= cutoff
    return {
        "registered": int(registered.sum()),
        "known_correct_accepted": int((registered & correct & accepted).sum()),
        "known_wrong_accepted": int((registered & ~correct & accepted).sum()),
        "known_shift_correct": int((registered & data[:, 2].astype(bool)).sum()),
        "remaining_shared": int(shared_unknown.sum()),
        "remaining_shared_accepted": int((shared_unknown & accepted).sum()),
        "individual": int(other_unknown.sum()),
        "individual_accepted": int((other_unknown & accepted).sum()),
    }


def choose(data, rule):
    distance = data[:, 4 + RULES.index(rule)]
    order = np.argsort(distance, kind="stable")
    values = distance[order]
    selected = data[order]
    registered = selected[:, 0] == 0
    correct = selected[:, 1].astype(bool)
    valid = selected[:, 3].astype(bool)
    good = np.cumsum(registered & correct & valid)
    wrong = np.cumsum(registered & ~correct & valid)
    unknown = np.cumsum(~registered & valid)
    edges = np.append(np.flatnonzero(values[:-1] != values[1:]), len(values) - 1)
    edges = edges[unknown[edges] <= int(RISK * (~registered).sum())]
    if not len(edges):
        return float(np.nextafter(values[0], -np.inf))
    index = max(edges, key=lambda i: (good[i], -wrong[i], -unknown[i], -values[i]))
    return float(values[index])


def summarize(rows, thresholds):
    pooled = np.concatenate(list(rows.values()))
    return {
        "distinct_clips": 17 * len(rows),
        "ungated": classify(pooled),
        "rules": {rule: {
            "total": classify(pooled, rule, cutoff),
            "by_speaker": {person: classify(data, rule, cutoff) for person, data in rows.items()},
        } for rule, cutoff in thresholds.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("runs/silent-camera"))
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    visual = VisualReader(args.runtime, beam=1, encoder_device=args.encoder_device)
    import torch
    torch.set_num_threads(1)
    visual.cv.setNumThreads(1)
    known, controls, shared = support_bank(visual, args.data_dir, download=args.download)
    labels = sorted(shared)
    model = PersonalCommands([(label, sample) for label in labels for sample in known[label][:3]])
    templates = np.concatenate([np.stack(controls), model.templates])

    def get(speakers):
        return panel(visual, args.data_dir, speakers, model, templates, labels, download=args.download)

    calibration = get(CALIBRATION)
    combined = np.concatenate(list(calibration.values()))
    thresholds = {rule: choose(combined, rule) for rule in RULES}
    print(json.dumps({
        "dataset": "TaL80",
        "source": "https://ultrasuite.github.io/data/tal_corpus/",
        "input": "Genuinely silent lower-face videos with supplied utterance boundaries and fixed cropping.",
        "design": "Three taught examples per phrase. Eight shared prompts form 28 two-command banks. "
                  "Each held-out clip is tested against each bank and pair-trials reuse the same video. "
                  "Each group contains different speakers. Reference examples and controls are from "
                  "participants outside all three groups.",
        "calibration_maximum_false_accept": RISK,
        "thresholds": thresholds,
        "calibration": summarize(calibration, thresholds),
        "holdout": summarize(get(HOLDOUT), thresholds),
        "audit": summarize(get(AUDIT), thresholds),
    }, indent=2))


if __name__ == "__main__":
    main()
