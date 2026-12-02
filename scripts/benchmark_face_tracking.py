"""Compare full-frame and adaptive face tracking on silent SoniSpeech recordings."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from opensilence.macos_worker import PERSONAL_APERTURE_THRESHOLD
from opensilence.visual import InsufficientVideo, VisualReader, VisualTake, file_frames
from scripts.benchmark_capture_quality import SESSIONS, observe
from scripts.benchmark_commands import load

VARIANTS = ("clean", "half_center", "half_left", "half_right", "half_center_dark", "blank", "still")


class FullFrameTake(VisualTake):
    def track_face(self, frame, timestamp_ms):
        return self.detect_face(frame, timestamp_ms, center=False)


def replay(cv, frames, variant):
    if variant == "clean":
        yield from frames
        return
    if variant in {"blank", "still"}:
        middle = frames[len(frames) // 2][1]
        fixture = np.full_like(middle, 90) if variant == "blank" else middle
        yield from ((time, fixture) for time, _ in frames)
        return
    offset = {"half_left": -0.12, "half_right": 0.12}.get(variant, 0)
    for time, frame in frames:
        height, width = frame.shape[:2]
        small = cv.resize(frame, (width // 2, height // 2), interpolation=cv.INTER_AREA)
        x, y = (width - small.shape[1]) // 2 + round(width * offset), (height - small.shape[0]) // 2
        view = cv.copyMakeBorder(small, y, height - small.shape[0] - y, x, width - small.shape[1] - x,
                                 borderType=cv.BORDER_REPLICATE)
        if variant == "half_center_dark":
            view = (view.astype(np.float32) * 0.52).astype(np.uint8)
        yield time, view


def measure(visual, take_class, frames, counts):
    with take_class(visual) as take:
        counts["takes"] += 1
        ready_at = observe(take, frames)
        counts["tracking_ready"] += ready_at is not None
        try:
            take.prepare(ready_at=ready_at)
        except InsufficientVideo as error:
            counts[error.hint] += 1
            return
        counts["prepared"] += 1
        counts["passed_motion_gate"] += take.lip_aperture_span(ready_at=ready_at) >= PERSONAL_APERTURE_THRESHOLD


def count():
    return {variant: Counter(takes=0, tracking_ready=0, prepared=0, passed_motion_gate=0)
            for variant in VARIANTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()
    if not 1 <= args.limit <= 15:
        parser.error("--limit must be between 1 and 15")
    visual = VisualReader(args.runtime, beam=1)
    methods = {"full_frame": FullFrameTake, "adaptive": VisualTake}
    totals = {name: count() for name in methods}
    sessions = {}
    for session in SESSIONS:
        folder, prompts = load(session, "silent_eval")
        segments = [segment for _, segment in sorted(prompts.items())
                    if segment["end"] - segment["start"] >= 2.5][-args.limit:]
        results = {name: count() for name in methods}
        for index, clip in enumerate(segments, 1):
            frames = [(time, visual.resize(frame)) for time, frame in file_frames(
                visual.cv, folder / "video.mp4", clip["start"], clip["end"] - clip["start"])]
            for variant in VARIANTS:
                inputs = list(replay(visual.cv, frames, variant))
                for name, take_class in methods.items():
                    measure(visual, take_class, inputs, results[name][variant])
            print(f"{session}: {index}/{len(segments)}", file=sys.stderr, flush=True)
        sessions[session] = results
        for name in methods:
            for variant in VARIANTS:
                totals[name][variant].update(results[name][variant])

    print(json.dumps({
        "dataset": "SoniSpeech",
        "source": "https://doi.org/10.7298/xjjr-9m85",
        "speakers": 1,
        "selection": f"Last {args.limit} ordered prompts per session with at least 2.5 seconds of video.",
        "input": "Full-face originally silent video with replay transformations.",
        "variants": {
            "half_center": "Half-resolution view centered in a frame with extended edge pixels.",
            "half_left": "Half-resolution view offset 12 percent of the frame width left.",
            "half_right": "Half-resolution view offset 12 percent of the frame width right.",
            "half_center_dark": "Half-resolution centered view at 52 percent brightness.",
            "blank": "Uniform gray frames.",
            "still": "One original frame repeated throughout the take.",
        },
        "sessions": sessions,
        "summary": totals,
    }, indent=2))


if __name__ == "__main__":
    main()
