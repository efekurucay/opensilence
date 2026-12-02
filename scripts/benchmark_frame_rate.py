"""Measure temporal resampling on prepared crops from silent SoniSpeech clips."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

from opensilence.personal import PersonalCommands, trajectory
from opensilence.recognition import word_errors
from opensilence.visual import VisualReader, file_frames
from scripts.benchmark_commands import load
from scripts.benchmark_visual import normalize

SESSIONS = ("009", "013", "016")
MODES = ((25, "source"), (15, "nearest"), (15, "linear"), (10, "nearest"), (10, "linear"))
QUERY_COUNT = 16


def resample(crops, fps, interpolation):
    if fps == 25:
        return crops
    length = len(crops)
    points = np.unique(np.round(np.arange(0, length, 25 / fps)).astype(int)).clip(max=length - 1)
    positions = np.arange(length)
    right = np.clip(np.searchsorted(points, positions), 1, len(points) - 1)
    left = right - 1
    blend = np.clip((positions - points[left]) / (points[right] - points[left]), 0, 1)
    if interpolation == "nearest":
        return crops[points[np.where(blend <= 0.5, left, right)]]
    blend = blend[:, None, None]
    return np.rint((1 - blend) * crops[points[left]] + blend * crops[points[right]]).astype(np.uint8)


def mouth_crops(visual, folder, prompt):
    start = prompt["start"]
    frames = file_frames(visual.cv, folder / "video.mp4", start, prompt["end"] - start)
    crops, _, _ = visual.prepare(frames)
    return crops


def evaluate(visual, session, counts):
    enrollment, training = load(session, "voiced_eval")
    footage, test = load(session, "silent_eval")
    known = sorted(test)[:20]
    if len(known) != 20 or any(training[key]["transcript"] != test[key]["transcript"] for key in known):
        raise ValueError(f"Enrollment labels do not match the silent prompts for session {session}")
    examples = [(key, trajectory(visual.reader.encode(mouth_crops(visual, enrollment, training[key])).numpy()))
                for key in known]
    model = PersonalCommands(examples, matcher="dtw")
    for index, key in enumerate(known[:QUERY_COUNT], 1):
        crops = mouth_crops(visual, footage, test[key])
        reference = normalize(test[key]["transcript"])
        for fps, method in MODES:
            encoding = visual.reader.encode(resample(crops, fps, method))
            recognized = model.predict(trajectory(encoding.numpy()))["text"]
            dictation = normalize(visual.reader.beam_search(encoding))
            edits, words = word_errors(reference, dictation)
            counts[f"{fps}-{method}"].update(takes=1, commands=int(recognized == key),
                                            dictation_exact=int(edits == 0), edits=edits, words=words)
        print(f"SoniSpeech {session} {index}/{QUERY_COUNT}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    visual = VisualReader(Path("runs/visual"), beam=12, encoder_device=args.encoder_device)
    visual.cv.setNumThreads(1)
    torch.set_num_threads(1)
    counts = {f"{fps}-{method}": Counter() for fps, method in MODES}
    for session in SESSIONS:
        evaluate(visual, session, counts)
    print(json.dumps({
        "source": "https://doi.org/10.7298/xjjr-9m85",
        "scope": "Prepared genuinely silent mouth crops with simulated camera frame rates.",
        "command_enrollment": "20 separately vocalized prompts per session; no distance cutoff.",
        "participants": 1,
        "sessions": SESSIONS,
        "encoder_device": args.encoder_device,
        "results": {name: {**values, "wer": values["edits"] / values["words"]}
                    for name, values in counts.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
