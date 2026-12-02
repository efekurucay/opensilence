"""Reproduce endpoint trimming on silent SoniSpeech clips.

Run from the repository after setting up the visual runtime:
    runs/visual/.venv/bin/python -m scripts.benchmark_mac_endpoints --encoder-device mps
The benchmark helpers also require sentencepiece==0.2.3.
"""

import argparse
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
from statistics import median
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from opensilence.recognition import word_errors
from opensilence.visual import InsufficientVideo, VisualReader, file_frames
from scripts.benchmark_macos_dictation import session_assets
from scripts.benchmark_visual import normalize

DEVELOPMENT = "001"
HELD_OUT = ("009", "018")
FPS = 25
CLIP_LIMIT = 20
MAX_TAKE_SECONDS = 10
SIMULATED_CASES = ("static", "jitter")


@dataclass(frozen=True)
class Rule:
    method: str
    aperture_threshold: float
    context_frames: int


RULES = tuple(Rule(method, threshold, context)
              for method in ("aperture", "combined")
              for context, threshold in itertools.product((5, 8), (0.035, 0.05)))
RULES += tuple(Rule("pixel", 0.035, context) for context in (5, 8))


@dataclass(frozen=True)
class Score:
    edits: int
    words: int
    seconds: float
    removed: int


def tracked_frames(visual, source, start, duration):
    with visual.take() as take:
        aperture = []
        for elapsed, image in file_frames(visual.cv, source, start, duration):
            # Keep the aperture trace aligned, including frames with no detected face.
            previous = len(take._mouth_openings)
            take.add(elapsed, image)
            aperture.append(take._mouth_openings[-1] if len(take._mouth_openings) > previous else np.nan)
        rois, _, _ = take.prepare()
        values = np.asarray(aperture)
        observed = np.flatnonzero(np.isfinite(values))
        if not len(observed):
            raise InsufficientVideo("No finite mouth aperture measurements")
        trace = np.interp(np.arange(len(values)), observed, values[observed])
        indices = visual.reader.resample(take.timestamps, len(values))
        return rois, trace[indices].astype(np.float32)


def natural_window(prompts, keys, index):
    item = prompts[keys[index]]
    start, end = item["start"], item["end"]
    previous = prompts[keys[index - 1]]["end"] if index else 0
    following = prompts[keys[index + 1]]["start"] if index + 1 < len(keys) else end
    leading_gap, trailing_gap = start - previous, following - end
    left = min(1.0, leading_gap - 0.15) if leading_gap >= 0.9 else 0
    right = min(1.2, trailing_gap - 0.15) if trailing_gap >= 0.9 else 0
    duration = end - start + left + right
    if (left or right) and duration <= MAX_TAKE_SECONDS:
        return start - left, duration
    return None


def prepare_session(visual, cache, session, source, prompts, keys):
    path = cache / f"features-{session}.npz"
    if path.exists():
        return path
    arrays = {}
    for i, key in enumerate(keys[:CLIP_LIMIT]):
        item = prompts[key]
        start, end = item["start"], item["end"]
        arrays[key], arrays[f"{key}.ap"] = tracked_frames(visual, source, start, end - start)
        window = natural_window(prompts, keys, i)
        if window is not None:
            try:
                arrays[f"{key}.natural"], arrays[f"{key}.natural.ap"] = tracked_frames(
                    visual, source, *window
                )
            except InsufficientVideo:
                arrays[f"{key}.natural.rejected"] = np.asarray(True)
        print(f"Cached {session}/{key}", file=sys.stderr)
    with NamedTemporaryFile(dir=cache, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary, **arrays)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return path


def synthetic_pad(visual, clip, aperture, key, kind):
    index = int(key.rsplit("_", 1)[1])
    left, right = ((24, 31), (18, 34), (35, 22), (28, 29))[index % 4]
    available = max(0, MAX_TAKE_SECONDS * FPS - len(clip))
    if left + right > available:
        left = int(left / (left + right) * available)
        right = available - left
    jitter = kind == "jitter"
    rng = np.random.default_rng(index + (100_000 if jitter else 0))
    pads, traces = [], []
    for length, frame, opening in ((left, clip[0], aperture[0]), (right, clip[-1], aperture[-1])):
        pixels = np.repeat(frame[None], length, axis=0)
        trace = np.repeat(opening, length)
        if jitter:
            cv = visual.cv
            height, width = frame.shape
            for i in range(length):
                elapsed = i / FPS
                transform = cv.getRotationMatrix2D(
                    (width / 2, height / 2), 0.8 * math.sin(4 * elapsed), 1
                )
                transform[:, 2] += (0.9 * math.sin(5 * elapsed), 0.7 * math.sin(6 * elapsed + 0.8))
                shifted = cv.warpAffine(frame, transform, (width, height), borderMode=cv.BORDER_REFLECT_101)
                adjusted = cv.convertScaleAbs(
                    shifted, alpha=1 + 0.05 * math.sin(7 * elapsed), beta=1.4 * math.sin(5 * elapsed)
                )
                pixels[i] = np.clip(adjusted.astype(np.int16) + rng.integers(-2, 3, frame.shape), 0, 255)
            trace += 0.008 * np.sin(np.arange(length) / FPS * 5) + rng.normal(0, 0.003, length)
        pads.append(pixels)
        traces.append(trace)
    return np.concatenate((pads[0], clip, pads[1])), np.concatenate((traces[0], aperture, traces[1]))


def endpoint(clip, aperture, rule):
    edge = 10
    if len(clip) < 30 or not np.isfinite(aperture).all() or np.ptp(aperture[:edge]) > 0.045:
        return 0
    baseline = np.median(aperture[:edge])
    aperture_motion = np.abs(aperture - baseline) > rule.aperture_threshold
    if rule.method == "aperture":
        motion = aperture_motion
    else:
        mouth = clip[:, 38:63, 24:72].astype(np.float32)
        mouth -= np.mean(mouth, axis=(1, 2), keepdims=True)
        reference = np.median(mouth[:edge], axis=0)
        pixel_motion = np.mean(np.abs(mouth - reference), axis=(1, 2)) > 10
        motion = pixel_motion if rule.method == "pixel" else aperture_motion | pixel_motion
    if motion[:edge].any():
        return 0
    for index in range(edge, min(46, len(motion) - 4)):
        if np.count_nonzero(motion[index:index + 5]) >= 3:
            return index - rule.context_frames if index >= 14 else 0
    return 0


def crop(clip, aperture, rule):
    if rule is None:
        return 0, len(clip)
    left = endpoint(clip, aperture, rule)
    right = len(clip) - endpoint(clip[::-1], aperture[::-1], rule)
    return (left, right) if right - left >= 18 else (0, len(clip))


def score_cases(reader, clip, aperture, rules, expected):
    decoded = {}
    scores = {}
    for rule in rules:
        start, end = crop(clip, aperture, rule)
        if (start, end) not in decoded:
            text, seconds = reader.read(clip[start:end])
            edits, words = word_errors(expected, normalize(text))
            decoded[start, end] = Score(edits, words, seconds, len(clip) - (end - start))
        scores[rule] = decoded[start, end]
    return scores


def evaluate(visual, cache, session, rules, *, extended_natural=False):
    folder, prompts = session_assets(session)
    source = folder / "video.mp4"
    keys = sorted(prompts)
    path = prepare_session(visual, cache, session, source, prompts, keys)
    scores = {rule: {} for rule in rules}
    natural_rejected = 0
    with np.load(path, allow_pickle=False) as stored:
        for i, key in enumerate(keys if extended_natural else keys[:CLIP_LIMIT]):
            expected = normalize(prompts[key]["transcript"])
            cases = {}
            if not extended_natural:
                clip, aperture = stored[key], stored[f"{key}.ap"]
                cases["clean"] = (clip, aperture)
                for case in SIMULATED_CASES:
                    cases[case] = synthetic_pad(visual, clip, aperture, key, case)
            if f"{key}.natural" in stored:
                cases["natural"] = stored[f"{key}.natural"], stored[f"{key}.natural.ap"]
            elif f"{key}.natural.rejected" in stored:
                natural_rejected += 1
            elif extended_natural:
                window = natural_window(prompts, keys, i)
                if window is not None:
                    try:
                        cases["natural"] = tracked_frames(visual, source, *window)
                    except InsufficientVideo:
                        natural_rejected += 1
            for case, (frames, trace) in cases.items():
                for rule, score in score_cases(visual.reader, frames, trace, rules, expected).items():
                    scores[rule].setdefault(case, []).append(score)
            if cases:
                print(f"Decoded {session}/{key} ({', '.join(cases)})", file=sys.stderr)
    return scores, natural_rejected


def aggregate(scores):
    edits = sum(score.edits for score in scores)
    words = sum(score.words for score in scores)
    return {
        "clips": len(scores), "edits": edits, "reference_words": words,
        "wer": edits / words, "exact_clips": sum(score.edits == 0 for score in scores),
        "median_inference_seconds": median(score.seconds for score in scores),
        "trimmed_clips": sum(score.removed > 0 for score in scores),
    }


def selected_rule(development):
    def edits(rule, case):
        return sum(score.edits for score in development[rule][case])

    def padded_edits(rule):
        return sum(edits(rule, case) for case in SIMULATED_CASES)

    eligible = [
        rule for rule in RULES
        if edits(rule, "clean") <= edits(None, "clean") + 1 and padded_edits(rule) < padded_edits(None)
    ]
    return min(eligible, key=lambda rule: (
        padded_edits(rule), edits(rule, "clean"),
        sum(score.removed > 0 for score in development[rule]["clean"]),
    ), default=None)


def compare(groups, rule, case, seed=20261202):
    rng = np.random.default_rng(seed)
    base, trimmed = [], []
    changes, words = np.zeros(20_000), np.zeros(20_000)
    for scores in groups:
        before = scores[None].get(case, [])
        after = scores[rule].get(case, [])
        if not before:
            continue
        pairs = list(zip(before, after, strict=True))
        base.extend(before)
        trimmed.extend(after)
        sampled = rng.integers(0, len(pairs), size=(len(changes), len(pairs)))
        differences = np.array([y.edits - x.edits for x, y in pairs])
        denominators = np.array([x.words for x in before])
        changes += differences[sampled].sum(axis=1)
        words += denominators[sampled].sum(axis=1)
    return {
        "baseline": aggregate(base),
        "trimmed": aggregate(trimmed),
        "paired_bootstrap_delta_percentage_points": (100 * np.percentile(changes / words, [2.5, 97.5])).tolist(),
    }


def benchmark(visual, cache):
    development, development_rejected = evaluate(visual, cache, DEVELOPMENT, (None, *RULES))
    winner = selected_rule(development)
    result = {
        "dataset": "SoniSpeech",
        "participants": 1,
        "encoder_device": str(visual.reader.enc_device),
        "decoder_beam": 12,
        "timing": "Video encoder and beam decoder time after mouth ROIs are available.",
        "development_session": DEVELOPMENT,
        "held_out_sessions": list(HELD_OUT),
        "takes_per_session": CLIP_LIMIT,
        "conditions": {
            "clean": "Annotated silent utterance bounds.",
            "static": "First and last mouth ROIs repeated for asymmetric delays, capped at a ten-second take.",
            "jitter": "Static ROIs with synthetic affine, exposure, and aperture jitter.",
            "natural": "Adjacent unannotated gaps retained on either edge without changing the end-to-end tracker.",
        },
        "selection": "Allow at most one added clean word error. Minimize combined static and jitter edits on 001.",
        "selected_rule": asdict(winner) if winner is not None else None,
        "development": {
            "natural_tracking_rejections": development_rejected,
            "candidates": [
                {"rule": asdict(rule) if rule is not None else None,
                 "cases": {case: aggregate(items) for case, items in cases.items()}}
                for rule, cases in development.items()
            ],
        },
    }
    if winner is None:
        return result
    all_cases = ("clean", *SIMULATED_CASES, "natural")
    held = {session: evaluate(visual, cache, session, (None, winner)) for session in HELD_OUT}
    result["held_out"] = {
        "cases": {case: compare([scores for scores, _ in held.values()], winner, case) for case in all_cases},
        "natural_tracking_rejections_by_session": {session: failures for session, (_, failures) in held.items()},
    }
    extended = {
        session: evaluate(visual, cache, session, (None, winner), extended_natural=True)
        for session in HELD_OUT
    }
    result["extended_natural"] = {
        "comparison": compare([scores for scores, _ in extended.values()], winner, "natural", seed=761),
        "by_session": {
            session: {"comparison": compare([scores], winner, "natural", seed=761),
                      "tracking_rejections": failures}
            for session, (scores, failures) in extended.items()
        },
    }
    result["bootstrap"] = "20,000 paired clip resamples within session. One participant limits external validity."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/endpoint-trim"))
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    visual = VisualReader(args.runtime, beam=12, encoder_device=args.encoder_device)
    print(json.dumps(benchmark(visual, args.cache_dir), indent=2))


if __name__ == "__main__":
    main()
