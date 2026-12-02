"""Replay genuine silent video with simulated webcam startup and frame loss."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from opensilence.macos_worker import PERSONAL_APERTURE_THRESHOLD
from opensilence.visual import InsufficientVideo, VisualReader, file_frames
from scripts.benchmark_commands import load


SESSIONS = ("009", "013", "016")
MODES = ("clean", "warmup_untrimmed", "warmup_trimmed", "half_rate", "gap", "still")


def observe(take, frames):
    ready_at = last_check = None
    for elapsed, frame in frames:
        take.add(elapsed, frame)
        if ready_at is not None or (last_check is not None and elapsed - last_check < 0.2):
            continue
        visible = take.tracking_visible()
        if visible is not None:
            last_check = elapsed
            if visible:
                ready_at = elapsed
    return ready_at


def record(take, counts, ready_at):
    counts["takes"] += 1
    try:
        take.prepare(ready_at=ready_at)
    except InsufficientVideo as exc:
        counts[exc.hint] += 1
        return
    counts["prepared"] += 1
    if take.lip_aperture_span(ready_at=ready_at) >= PERSONAL_APERTURE_THRESHOLD:
        counts["passed_motion_gate"] += 1


def evaluate(visual, folder, prompts, session, limit):
    results = {mode: Counter(takes=0, prepared=0, passed_motion_gate=0) for mode in MODES}
    for number, (_, segment) in enumerate(sorted(prompts.items())[:limit], 1):
        start = segment["start"]
        duration = segment["end"] - start
        frames = [(elapsed, visual.resize(frame)) for elapsed, frame in
                  file_frames(visual.cv, folder / "video.mp4", start, duration)]
        if not frames:
            raise ValueError(f"No source frames for session {session}, take {number}")
        with visual.take() as take:
            ready = observe(take, frames)
            record(take, results["clean"], ready)
        blank = np.zeros_like(frames[0][1])
        warmup = [(i / 30, blank) for i in range(48)]
        warmup += [(t + 1.6, frame) for t, frame in frames]
        with visual.take() as take:
            ready = observe(take, warmup)
            record(take, results["warmup_untrimmed"], None)
            record(take, results["warmup_trimmed"], ready)
        midpoint = frames[-1][0] / 2
        variants = {
            "half_rate": frames[::2],
            "gap": [(t, frame) for t, frame in frames if abs(t - midpoint) > 0.22],
            "still": [(t, frames[len(frames) // 2][1]) for t, _ in frames],
        }
        for mode, variant in variants.items():
            with visual.take() as take:
                ready = observe(take, variant)
                record(take, results[mode], ready)
        print(f"{session}: {number}/{limit}", file=sys.stderr, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--sessions", nargs="+", choices=SESSIONS, default=SESSIONS)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.limit <= 20:
        parser.error("--limit must be between 1 and 20")
    visual = VisualReader(args.runtime, beam=1)
    summaries = {}
    for session in args.sessions:
        folder, prompts = load(session, "silent_eval")
        summaries[session] = evaluate(visual, folder, prompts, session, args.limit)
    combined = {mode: Counter(takes=0, prepared=0, passed_motion_gate=0) for mode in MODES}
    for result in summaries.values():
        for mode, counts in result.items():
            combined[mode].update(counts)
    print(json.dumps({
        "dataset": "SoniSpeech",
        "source": "https://doi.org/10.7298/xjjr-9m85",
        "speakers": 1,
        "input": "Originally silent full-face video replay with synthetic timing and still controls",
        "personal_aperture_threshold": PERSONAL_APERTURE_THRESHOLD,
        "sessions": summaries,
        "combined": combined,
    }, indent=2))


if __name__ == "__main__":
    main()
