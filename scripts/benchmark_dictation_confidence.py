"""Measure how well decoder agreement selects accurate silent dictation."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from opensilence.recognition import word_errors
from opensilence.visual import InsufficientVideo, VisualReader, file_frames
from scripts.benchmark_external_dictation import CACHE, DATASET, REVISION, clips
from scripts.benchmark_macos_dictation import session_assets
from scripts.benchmark_visual import normalize

CALIBRATION = "001"
HOLDOUT = ("009", "013", "016", "018")
SIGNALS = ("beam_consensus", "greedy_consensus", "ctc_token_posterior", "mean_consensus")
COVERAGE_FLOORS = (0.2, 0.4, 0.6)


def agreement(text, other):
    edits, words = word_errors(text, other)
    return 1 - edits / max(words, len(other.split()), 1)


@torch.no_grad()
def score(reader, encoding, reference):
    candidates = [normalize(text) for text in reader.beam_search(encoding, nbest=5)]
    top = candidates[0] if candidates else ""
    alternatives = [agreement(top, text) for text in candidates[1:]]
    beam = float(np.mean(alternatives)) if alternatives else -1.0
    greedy = agreement(top, normalize(reader.greedy(encoding)))
    probabilities = reader.model.ctc.log_softmax(encoding[None])[0].exp()
    probability, token = probabilities.max(dim=-1)
    emitted = (token > 0) & (token < len(reader.token_list) - 1)
    posterior = probability[emitted].mean().item() if emitted.any() else 0.0
    errors, words = word_errors(reference, top)
    return {
        "errors": errors,
        "words": words,
        "decoded": bool(top),
        "signals": dict(zip(SIGNALS, (beam, greedy, posterior, (beam + greedy) / 2), strict=True)),
    }


def sonispeech(visual, session):
    folder, prompts = session_assets(session)
    rows = []
    for index, (_, prompt) in enumerate(sorted(prompts.items()), 1):
        reference = normalize(prompt["transcript"])
        frames = file_frames(visual.cv, folder / "video.mp4", prompt["start"], prompt["end"] - prompt["start"])
        try:
            crops, *_ = visual.prepare(frames)
        except InsufficientVideo:
            words = len(reference.split())
            rows.append({"errors": words, "words": words, "decoded": False, "signals": {}})
        else:
            rows.append(score(visual.reader, visual.reader.encode(crops), reference))
        if index % 10 == 0:
            print(f"{session}: {index}/{len(prompts)}", file=sys.stderr, flush=True)
    return rows


def summarize(rows, signal=None, cutoff=None):
    selected = rows if signal is None else [
        row for row in rows if row["decoded"] and row["signals"][signal] >= cutoff
    ]
    errors = sum(row["errors"] for row in selected)
    words = sum(row["words"] for row in selected)
    return {
        "attempts": len(rows),
        "selected": len(selected),
        "exact": sum(row["errors"] == 0 for row in selected),
        "decoded": sum(row["decoded"] for row in selected),
        "word_edits": errors,
        "words": words,
        "wer": errors / words if words else None,
    }


def calibrate(rows):
    rules = {}
    for signal in SIGNALS:
        values = sorted({row["signals"][signal] for row in rows if row["decoded"]})
        options = [(cutoff, summarize(rows, signal, cutoff)) for cutoff in values]
        rules[signal] = {}
        for floor in COVERAGE_FLOORS:
            eligible = [(cutoff, counts) for cutoff, counts in options
                        if counts["selected"] >= floor * len(rows) and counts["wer"] is not None]
            if not eligible:
                raise ValueError(f"Calibration output did not reach the {floor:.0%} coverage floor")
            cutoff, counts = min(eligible, key=lambda option: (option[1]["wer"], -option[1]["selected"]))
            rules[signal][str(floor)] = {"cutoff": cutoff, "metrics": counts}
    return rules


def report(rows, rules):
    return {
        "unselected": summarize(rows),
        "gated": {
            signal: {floor: summarize(rows, signal, entry["cutoff"]) for floor, entry in floors.items()}
            for signal, floors in rules.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    visual = VisualReader(Path("runs/visual"), beam=12, encoder_device=args.encoder_device)
    visual.cv.setNumThreads(1)
    development = sonispeech(visual, CALIBRATION)
    rules = calibrate(development)
    holdout = {session: sonispeech(visual, session) for session in HOLDOUT}
    CACHE.mkdir(exist_ok=True)
    external = [score(visual.reader, encoding, reference)
                for _, _, reference, encoding, _ in clips(visual.reader)]
    print(json.dumps({
        "input": "Physically silent takes with SoniSpeech full-face video and Heard mouth crops",
        "sonispeech": "https://doi.org/10.7298/xjjr-9m85",
        "sonispeech_participants": 1,
        "heard_revision": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
        "encoder_device": args.encoder_device,
        "decoder": "Auto-AVSR beam 12 and 5 hypotheses",
        "selection": "Choose the lowest development WER subject to each development coverage floor.",
        "calibration_session": CALIBRATION,
        "calibration": summarize(development),
        "cutoffs": rules,
        "held_out": report([row for rows in holdout.values() for row in rows], rules),
        "external": report(external, rules),
        "sessions": {session: report(rows, rules) for session, rows in holdout.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
