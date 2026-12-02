"""Check command recognition when fallback tracking recovers a smaller face."""
from collections import Counter
import json
from pathlib import Path
import sys

from opensilence.macos_worker import PERSONAL_APERTURE_THRESHOLD
from opensilence.personal import PersonalCommands, encode
from opensilence.visual import InsufficientVideo, VisualReader, VisualTake, file_frames
from scripts.benchmark_capture_quality import observe
from scripts.benchmark_commands import load
from scripts.benchmark_face_tracking import FullFrameTake, replay

SESSIONS = ("009", "013", "016")
MODES = ("clean", "half_center_dark", "half_left", "half_right")
CLASSES = {"full_frame": FullFrameTake, "adaptive": VisualTake}


def clip_frames(visual, folder, segment):
    start, end = segment["start"], segment["end"]
    return [(x, visual.resize(frame)) for x, frame in
            file_frames(visual.cv, folder / "video.mp4", start, end - start)]


def fit_model(visual, session, known):
    folder, prompts = load(session, "voiced_eval")
    vectors = []
    for key in known:
        rois = visual.prepare(clip_frames(visual, folder, prompts[key]))
        embedding, _ = encode(visual, rois)
        vectors.append((key, embedding))
    return PersonalCommands(vectors, matcher="dtw")


def attempt(visual, model, take_class, inputs, expected):
    with take_class(visual) as take:
        ready_at = observe(take, inputs)
        try:
            prepared = take.prepare(ready_at=ready_at)
        except InsufficientVideo:
            return "unusable"
        if take.lip_aperture_span(ready_at=ready_at) < PERSONAL_APERTURE_THRESHOLD:
            return "motion_miss"
    sample, _ = encode(visual, prepared)
    recognized = model.predict(sample)["text"]
    if not recognized:
        return "unmatched"
    if expected is None:
        return "unknown_guessed"
    return "correct" if recognized == expected else "wrong"


def main():
    visual = VisualReader(Path("runs/visual"), beam=1, encoder_device="mps")
    import torch
    torch.set_num_threads(1)
    visual.cv.setNumThreads(1)
    counts = {method: {mode: {"registered": Counter(), "unregistered": Counter()} for mode in MODES}
              for method in CLASSES}
    for session in SESSIONS:
        folder, prompts = load(session, "silent_eval")
        keys = sorted(prompts)
        known = keys[:20]
        model = fit_model(visual, session, known)
        panel = [*known, *keys[30:40]]
        for index, key in enumerate(panel, 1):
            frames = clip_frames(visual, folder, prompts[key])
            expected = key if key in known else None
            group = "registered" if expected is not None else "unregistered"
            for mode in MODES:
                inputs = list(replay(visual.cv, frames, mode))
                for name, cls in CLASSES.items():
                    status = attempt(visual, model, cls, inputs, expected)
                    counts[name][mode][group][status] += 1
            print(f"{session}: {index}/{len(panel)}", file=sys.stderr, flush=True)
    print(json.dumps({
        "dataset": "SoniSpeech",
        "source": "https://doi.org/10.7298/xjjr-9m85",
        "speaker_count": 1,
        "sessions": SESSIONS,
        "training": "20 distinct prompts per session, one separately recorded voiced clip per prompt.",
        "test": "True silent repetitions of the 20 prompts and 10 different prompts per session.",
        "method": "20-way DTW with no distance rejection, replayed under modified lighting and framing.",
        "results": counts,
    }, indent=2))


if __name__ == "__main__":
    main()
