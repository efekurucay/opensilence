"""Reproduce the expanded TaL80 silent enrollment benchmark.

With the visual runtime and sentencepiece set up, run
runs/visual/.venv/bin/python -m scripts.benchmark_silent_enrollment --encoder-device mps --download
to fetch the required clips and print aggregate JSON.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from opensilence.visual import VisualReader
from scripts.benchmark_silent_rejection import (
    CALIBRATION, SUPPORT, all_rows, calibrate, load, metadata, objective, panel, support_bank, totals,
)

EXTRA = ("36fs", "37fe", "38me", "39ms", "40fs", "41me", "42fe", "43fs",
         "44fs", "45fe", "46fs", "47ms", "48ms", "49fe", "50ms", "64me")
HOLD = ("51fe", "52fs", "53fe", "54mn", "55fs", "56me", "57ms", "58fs",
        "59fe", "60ms", "61fs", "62me", "63me")
SIZES = (4, 8, 12, 20)
GATE = "unregistered_ratio"
CALIBRATION_BUDGET = 0.05


def enroll(visual, root, *, download):
    supported, controls, shared = support_bank(visual, root, download=download)
    for speaker in EXTRA:
        prompts = metadata(root, speaker, download=download)
        if not set(shared).issubset(prompts):
            raise ValueError(f"{speaker} is missing a shared TaL80 prompt")
        examples = load(visual, root, speaker, {key: prompts[key] for key in shared}, download=download)
        if len(examples) != len(shared):
            raise ValueError(f"{speaker} is missing a usable shared TaL80 clip")
        for key, example in examples.items():
            supported[key].append(example)
    return supported, controls, shared


def evaluate(visual, root, *, download, calibration_only):
    supported, controls, shared = enroll(visual, root, download=download)
    banks = {size: {label: items[:size] for label, items in supported.items()} for size in SIZES}
    candidates = {}
    for size, bank in banks.items():
        observations = panel(visual, root, bank, controls, shared, CALIBRATION, download=download)["multi_min"]
        cutoff, metrics = calibrate(all_rows(observations), GATE, CALIBRATION_BUDGET)
        candidates[str(size)] = {
            "threshold": cutoff,
            "calibration": metrics,
            "support_counts": dict(sorted(Counter(map(len, bank.values())).items())),
        }

    def selection_rank(size):
        metrics = candidates[str(size)]["calibration"]
        return metrics["top1"], objective(metrics), -size

    selected = max(SIZES, key=selection_rank)
    print(f"Calibration selected {selected} examples per shared label", file=sys.stderr, flush=True)
    result = {
        "dataset": "TaL80",
        "source": "https://ultrasuite.github.io/data/tal_corpus/",
        "input": "Physically silent, prerecorded lower-face videos with supplied boundaries.",
        "encoder": {"model": "Auto-AVSR LRS3_V_WER19.1", "device": str(visual.reader.enc_device)},
        "scope": "20 registered labels, eight labels evaluated on unvoiced held-out takes.",
        "classification": "DTW with band 7. The smallest distance to any example defines each label's score.",
        "gate": "Divide the best registered distance by the nearest distance to one of nine unrelated control examples.",
        "calibration_false_accept_budget": CALIBRATION_BUDGET,
        "selection": "Choose using calibration speakers only. Maximize top-1, then correct accepts, then minimize wrong registered accepts, unrelated accepts, and examples per shared label.",
        "initial_enrollment_speakers": ["01fi", "02fe"],
        "additional_enrollment_and_control_speakers": list(SUPPORT),
        "support_speakers_added": list(EXTRA),
        "extra_support_availability": "35fs has seven shared prompts. 64me supplies eight and is used only for enrollment.",
        "calibration_speakers": list(CALIBRATION),
        "holdout_speakers": list(HOLD),
        "support_sizes": candidates,
        "selected_support_size": selected,
    }
    if calibration_only:
        return result
    result["holdout"] = {}
    for size in dict.fromkeys((SIZES[0], selected)):
        observations = panel(visual, root, banks[size], controls, shared, HOLD, download=download)["multi_min"]
        cutoff = candidates[str(size)]["threshold"]
        result["holdout"][str(size)] = {
            "total": totals(all_rows(observations), GATE, cutoff),
            "by_speaker": {speaker: totals(rows, GATE, cutoff) for speaker, rows in observations.items()},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=Path("runs/silent-camera"), type=Path)
    parser.add_argument("--runtime", default=Path("runs/visual"), type=Path)
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    visual = VisualReader(args.runtime, beam=1, encoder_device=args.encoder_device)
    import torch
    torch.set_num_threads(1)
    visual.cv.setNumThreads(1)
    result = evaluate(visual, args.data_dir, download=args.download, calibration_only=args.calibration_only)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
