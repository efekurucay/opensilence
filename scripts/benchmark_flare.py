"""Compare Auto-AVSR and FLARE on genuine silent video."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from opensilence.recognition import word_errors
from opensilence.visual import InsufficientVideo, VisualReader, file_frames
from scripts.benchmark_commands import load
from scripts.benchmark_external_dictation import CACHE, DATASET, REVISION, clips, pair_file
from scripts.benchmark_visual import normalize

FLARE_WRAPPER = "https://github.com/KeWang0622/silent-dictation/tree/23e266193062e27692a6a5ebdc4398ecdc47589b"
SESSIONS = ("009", "013", "016")
TWO_STREAM = "flare_mouth_and_face"
MOUTH = "flare_mouth"


def prepare_flare(visual, frames, face_model):
    from silentdict.face import FaceTracker
    from silentdict.roi import MouthCropper, frames_to_clip

    cv = visual.cv
    tracker = FaceTracker(face_model)
    observations = []
    try:
        for elapsed, original in frames:
            frame = visual.resize(original)
            obs = tracker(cv.cvtColor(frame, cv.COLOR_BGR2RGB), round(elapsed * 1000))
            observations.append(SimpleNamespace(ts=elapsed, gray=cv.cvtColor(frame, cv.COLOR_BGR2GRAY), obs=obs))
    finally:
        tracker.close()
    return frames_to_clip(observations, MouthCropper(), trim=False, face=True)


def decode(flare, lip, face=None):
    candidates = flare(lip, face=face, nbest=1)
    return candidates[0].text if candidates else ""


def count(totals, reference, text, seconds):
    prediction = normalize(text)
    edits, words = word_errors(reference, prediction)
    totals.update(takes=1, edits=edits, words=words, exact=int(edits == 0),
                  empty=int(not prediction), processing_seconds=seconds)


def rates(methods):
    return {method: {**counts, "wer": counts["edits"] / counts["words"] if counts["words"] else None}
            for method, counts in methods.items()}


def sonispeech(visual, flare, face_model):
    methods = {name: Counter() for name in ("auto_avsr", TWO_STREAM, MOUTH)}
    for session in SESSIONS:
        folder, prompts = load(session, "silent_eval")
        panel = sorted(prompts.items())[::5]
        for index, (_, prompt) in enumerate(panel, 1):
            start = prompt["start"]
            frames = list(file_frames(visual.cv, folder / "video.mp4", start, prompt["end"] - start))
            reference = normalize(prompt["transcript"])
            began = monotonic()
            try:
                text = visual.read(frames)["text"]
            except InsufficientVideo:
                text = ""
            count(methods["auto_avsr"], reference, text, monotonic() - began)

            began = monotonic()
            try:
                prepared = prepare_flare(visual, frames, face_model)
            except ValueError:
                elapsed = monotonic() - began
                for name in (TWO_STREAM, MOUTH):
                    count(methods[name], reference, "", elapsed)
            else:
                preprocessing = monotonic() - began
                for name, face in ((TWO_STREAM, prepared.face), (MOUTH, None)):
                    began = monotonic()
                    text = decode(flare, prepared.lip, face)
                    count(methods[name], reference, text, preprocessing + monotonic() - began)
            print(f"SoniSpeech {session} {index}/{len(panel)}", file=sys.stderr, flush=True)
    return rates(methods)


def heard(visual, flare):
    CACHE.mkdir(exist_ok=True)
    methods = {name: Counter() for name in ("auto_avsr", MOUTH)}
    for clip_id, _, reference, encoding, _ in clips(visual.reader):
        with np.load(io.BytesIO(pair_file(f"pairs/{clip_id}.npz", 8 * 1024 * 1024)), allow_pickle=False) as data:
            crops = data["crops"]
        count(methods["auto_avsr"], reference, visual.reader.beam_search(encoding), 0)
        count(methods[MOUTH], reference, decode(flare, crops), 0)
    for counts in methods.values():
        del counts["processing_seconds"]
    return rates(methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flare-wrapper", type=Path, required=True)
    parser.add_argument("--flare-weights", type=Path, required=True)
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    sys.path.insert(0, str(args.flare_wrapper.resolve()))
    from silentdict import paths
    from silentdict.flare.reader import FlareReader

    paths.FLARE_WEIGHTS = args.flare_weights.resolve()
    torch.set_num_threads(2)
    runtime = Path("runs/visual")
    visual = VisualReader(runtime, beam=12, encoder_device=args.encoder_device)
    visual.cv.setNumThreads(1)
    flare = FlareReader(device=args.encoder_device, personal=False)
    face_model = runtime / "engine/models/face_landmarker.task"
    print(json.dumps({
        "encoder_device": args.encoder_device,
        "flare_wrapper": FLARE_WRAPPER,
        "input": "Genuinely silent articulation. No audio, personalization or postprocessing.",
        "sonispeech": {
            "source": "https://doi.org/10.7298/xjjr-9m85",
            "participants": 1,
            "sessions": SESSIONS,
            "results": sonispeech(visual, flare, face_model),
        },
        "heard": {
            "source": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
            "input": "Prepared mouth crops",
            "results": heard(visual, flare),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
