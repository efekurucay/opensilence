"""Reproduce decoder and no-motion measurements on SoniSpeech silent sessions.

The visual environment also needs sentencepiece==0.2.3 for the benchmark helpers.
"""

import argparse
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from opensilence.macos_worker import DICTATION_APERTURE_THRESHOLD
from opensilence.recognition import word_errors
from opensilence.visual import InsufficientVideo, VisualReader, file_frames
from scripts.benchmark_commands import ASSET_06, load
from scripts.benchmark_visual import normalize
from scripts.benchmark_visual_adaptation import ROOT as FEATURE_CACHE
from scripts.benchmark_visual_adaptation import features, fetch_session

RUNTIME = Path("runs/visual")
DEVELOPMENT = "001"
HELD_OUT = ("009", "018")


@dataclass(frozen=True)
class Decoder:
    beam: int | None
    ctc_weight: float = 0.1
    length_bonus: float = 0.0
    pre_beam_ratio: float = 1.5


BASELINE = Decoder(12)
HELD_OUT_DECODERS = (BASELINE, Decoder(6), Decoder(4), Decoder(8, 0.3, 0.5), Decoder(None))


def development_decoders():
    widths = [Decoder(width) for width in (12, 4, 6, 8, 16, 24)]
    joint = [Decoder(8, weight, bonus) for weight, bonus in
             itertools.product((0, 0.1, 0.3, 0.5, 0.7), (0, 0.5, 1))]
    broader = [Decoder(8, 0.3, 0, 4), Decoder(8, 0.1, 0, 4),
               Decoder(4, 0.1, 0, 4), Decoder(8, 0.3, 0, 10)]
    return list(dict.fromkeys(widths + joint + broader + [Decoder(None)]))


def session_assets(session):
    if session == "018":
        return fetch_session(RUNTIME / "samples", f"SoniSpeech_silent_eval/session_{session}", ASSET_06)
    return load(session, "silent_eval")


def install_decoder(reader, config):
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.scorers.length_bonus import LengthBonus

    if config.beam is None:
        return reader.greedy
    vocabulary = len(reader.token_list)
    scorers = reader.model.scorers()
    scorers["length_bonus"] = LengthBonus(vocabulary)
    reader.beam = BatchBeamSearch(
        scorers=scorers, weights={"decoder": 1 - config.ctc_weight, "ctc": config.ctc_weight,
                                  "length_bonus": config.length_bonus},
        beam_size=config.beam, vocab_size=vocabulary, sos=vocabulary - 1, eos=vocabulary - 1,
        token_list=reader.token_list, pre_beam_ratio=config.pre_beam_ratio,
        pre_beam_score_key="decoder",
    ).to(reader.device).eval()
    return reader.beam_search


def run_decoders(session, limit):
    visual = VisualReader(RUNTIME, beam=12)
    reader = visual.reader
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    samples = features(visual, *session_assets(session), limit=20)[:limit]
    variants = development_decoders() if session == DEVELOPMENT else HELD_OUT_DECODERS
    results = []
    for config in variants:
        decode = install_decoder(reader, config)
        timings = []
        errors = words = exact = 0
        for encoding, reference in samples:
            started = time.perf_counter()
            transcript = normalize(decode(encoding))
            timings.append(time.perf_counter() - started)
            changes, reference_words = word_errors(reference, transcript)
            errors += changes
            words += reference_words
            exact += changes == 0
        results.append({
            "config": asdict(config), "word_edits": errors, "reference_words": words,
            "wer": errors / words, "exact": exact, "clips": len(samples),
            "median_decode_seconds": statistics.median(timings),
        })
    return results


def still_control(visual, source, start, seed):
    cv = visual.cv
    frames = file_frames(cv, source, start + 0.3, 0.07)
    try:
        _, frame = next(frames)
    finally:
        frames.close()
    frame = visual.resize(frame)
    height, width = frame.shape[:2]
    generator = np.random.default_rng(seed)
    for index in range(42):
        elapsed = index / 30
        transform = cv.getRotationMatrix2D((width * 0.5, height * 0.5),
                                           1.5 * math.sin(elapsed * 4), 1 + 0.007 * math.sin(elapsed * 7))
        transform[:, 2] += (4 * math.sin(elapsed * 5), 3 * math.sin(elapsed * 7 + 0.7))
        shifted = cv.warpAffine(frame, transform, (width, height), borderMode=cv.BORDER_REFLECT_101)
        shifted = cv.convertScaleAbs(shifted, alpha=1 + 0.08 * math.sin(elapsed * 5 + 0.7),
                                     beta=2 * math.sin(elapsed * 6))
        noise = generator.integers(-2, 3, shifted.shape[:2], dtype=np.int16)
        yield elapsed, np.clip(shifted.astype(np.int16) + noise[..., None], 0, 255).astype(np.uint8)


def measure_motion(visual, raw, *, decode=False):
    with visual.take() as take:
        for elapsed, frame in raw:
            take.add(elapsed, frame)
        try:
            prepared = take.prepare()
        except InsufficientVideo:
            return 0.0, False
        decoded = bool(normalize(visual.decode(prepared)["text"])) if decode else False
        return take.lip_aperture_span(), decoded


def run_motion(session, limit):
    visual = VisualReader(RUNTIME, beam=6)
    folder, prompts = session_assets(session)
    video = folder / "video.mp4"
    utterances, controls, uncapped_output = [], [], 0
    for seed, key in enumerate(sorted(prompts)[:limit]):
        sample = prompts[key]
        start, duration = sample["start"], sample["end"] - sample["start"]
        aperture, _ = measure_motion(visual, file_frames(visual.cv, video, start, duration))
        utterances.append(aperture)
        aperture, decoded = measure_motion(visual, still_control(visual, video, start, seed), decode=True)
        controls.append(aperture)
        uncapped_output += decoded
    return {
        "threshold": DICTATION_APERTURE_THRESHOLD,
        "spoken_silently": len(utterances),
        "spoken_silently_accepted": sum(value >= DICTATION_APERTURE_THRESHOLD for value in utterances),
        "minimum_speech_aperture_span": min(utterances),
        "synthetic_still_controls": len(controls),
        "synthetic_still_controls_rejected": sum(value < DICTATION_APERTURE_THRESHOLD for value in controls),
        "maximum_still_aperture_span": max(controls),
        "synthetic_controls_with_text_without_gate": uncapped_output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("decoder", "motion"))
    parser.add_argument("--session", choices=(DEVELOPMENT, *HELD_OUT))
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.limit <= 20:
        parser.error("--limit must be between 1 and 20")
    run = run_decoders if args.suite == "decoder" else run_motion
    sessions = (args.session,) if args.session else (DEVELOPMENT, *HELD_OUT)
    result = {
        "dataset": "SoniSpeech",
        "input": "video-only",
        "participants": 1,
        "development_session": DEVELOPMENT,
        "held_out_sessions": HELD_OUT,
    }
    if args.suite == "motion":
        result["controls"] = "Fixed-pose video generated from one source frame with affine and lighting jitter."
        result["control_decoder_beam"] = 6
    else:
        result["timing"] = "Median decoder time after visual features are available."
    result["sessions"] = {session: run(session, args.limit) for session in sessions}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
