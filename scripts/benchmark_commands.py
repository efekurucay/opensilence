"""Compare pixel and learned visual templates on paired SoniSpeech video."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from opensilence.fusion_capture import camera_features
from opensilence.personal import PersonalCommands, extract, select_distance
from opensilence.recognition import fit_commands
from opensilence.visual import InsufficientVideo, VisualReader, file_frames
from scripts.benchmark_fusion import ARCHIVES, BASE, ROOT, RUNTIME, record
from scripts.benchmark_visual import DatasetArchive, normalize

ASSET_05 = ("c82eb8d5-df79-4452-8ddd-f42e18c24aab", 8542566085)
ASSET_06 = ("3672ed72-2445-46c5-be2d-fb61ef8bd548", 8543582800)
SESSIONS = {
    "001": {"voiced_eval": ARCHIVES["voiced_eval"], "silent_eval": ARCHIVES["silent_eval"]},
    "009": {"voiced_eval": ASSET_05, "silent_eval": ARCHIVES["silent_eval"]},
    "013": {"voiced_eval": ASSET_05, "silent_eval": ASSET_05},
    "016": {"voiced_eval": ASSET_05, "silent_eval": ASSET_06},
}


def load(session, mode, *, include_video=True):
    name = f"SoniSpeech_{mode}/session_{session}"
    if mode == "silent_eval":
        folder = RUNTIME / "samples" / name
    else:
        folder = ROOT / mode / f"session_{session}"
    folder.mkdir(parents=True, exist_ok=True)
    names = ("transcript.json", "video.mp4") if include_video else ("transcript.json",)
    missing = [file for file in names if not (folder / file).is_file()]
    if missing:
        asset, size = SESSIONS[session][mode]
        with ZipFile(DatasetArchive(f"{BASE}{asset}/content", size)) as archive:
            for file in missing:
                (folder / file).write_bytes(archive.read(f"{name}/{file}"))
    return folder, json.loads((folder / "transcript.json").read_text())


def evaluate(session, timing_stress=False):
    voiced, silent = (load(session, mode) for mode in ("voiced_eval", "silent_eval"))
    labels = sorted(silent[1])[:20]
    if len(labels) != 20 or any(voiced[1][key]["transcript"] != silent[1][key]["transcript"]
                               for key in labels):
        raise ValueError("voiced and silent prompts do not match")
    reader = VisualReader(RUNTIME, beam=1)

    def samples(data, ids, articulation, include_pixels, offset=0):
        folder, prompts = data
        learned, pixels = [], []
        for label in ids:
            clip = prompts[label]
            start, duration = clip["start"] + offset, clip["end"] - clip["start"]

            def frames():
                return file_frames(reader.cv, folder / "video.mp4", start, duration)

            try:
                features, _ = extract(reader, frames())
            except InsufficientVideo:
                features = None
            learned.append((label, features))
            if include_pixels:
                try:
                    times, points = camera_features(frames(), RUNTIME)
                    pixels.append(record("sonispeech-camera", articulation, label,
                                         articulation, times, points))
                except ValueError:
                    pixels.append(None)
        return learned, pixels

    train, train_pixels = samples(voiced, labels, "vocalized", include_pixels=True)
    test, test_pixels = samples(silent, labels, "silent", include_pixels=True)
    enrolled = {normalize(silent[1][label]["transcript"]).strip() for label in labels}
    negatives = [label for label, clip in sorted(silent[1].items())
                 if normalize(clip["transcript"]).strip() not in enrolled][:20]
    if len(enrolled) != 20 or len(negatives) != 20:
        raise ValueError("the session needs 20 distinct commands and 20 unrelated prompts")
    unknown, _ = samples(silent, negatives, "silent", include_pixels=False)
    model = PersonalCommands([(label, value) for label, value in train if value is not None])
    baseline = fit_commands([value for value in train_pixels if value is not None])
    rows = []
    for (label, features), pixels in zip(test, test_pixels, strict=True):
        result = model.predict(features) if features is not None else None
        rows.append({"id": label, "learned_correct": result is not None and result["text"] == label,
                     "pixel_correct": pixels is not None and baseline.predict(pixels)["prediction"] == label,
                     "distance": None if result is None else result["distance"],
                     "margin": None if result is None else result["margin"]})
    unknown_rows = []
    for label, features in unknown:
        result = model.predict(features) if features is not None else None
        unknown_rows.append({"id": label, "distance": None if result is None else result["distance"],
                             "margin": None if result is None else result["margin"]})
    report = {"dataset": "SoniSpeech", "session": session,
              "scope": "one voiced example per class, separately recorded silent test, one participant",
              "commands": len(rows), "majority_correct": 1,
              "pixel_correct": sum(row["pixel_correct"] for row in rows),
              "learned_correct": sum(row["learned_correct"] for row in rows),
              "learned_enrolled": len(model.labels), "pixel_enrolled": len(baseline.labels),
              "results": rows, "unregistered_results": unknown_rows}
    if timing_stress:
        delayed, _ = samples(silent, labels, "silent", include_pixels=False, offset=0.25)
        report["timing_stress"] = {
            "test_offset_seconds": 0.25,
            "strict_correct": sum(
                model.rank(model.distances(value, tolerance=0), 0, 2)["text"] == label
                for label, value in delayed if value is not None
            ),
            "tolerant_correct": sum(
                model.predict(value)["text"] == label for label, value in delayed if value is not None
            ),
        }
    return report


def selective_summary(report, threshold):
    known = report["results"]
    unknown = report["unregistered_results"]

    def accepted(row):
        return (row["distance"] is not None and row["margin"] > 0
                and row["distance"] <= threshold)

    return {
        "maximum_distance": threshold,
        "known_accepted": sum(map(accepted, known)),
        "known_correct_and_accepted": sum(row["learned_correct"] and accepted(row) for row in known),
        "unregistered_accepted": sum(map(accepted, unknown)),
    }


def calibrate(report):
    known = [row["distance"] if row["learned_correct"] else None for row in report["results"]]
    unknown = [row["distance"] if row["margin"] is not None and row["margin"] > 0 else None
               for row in report["unregistered_results"]]
    return select_distance(known, unknown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", choices=SESSIONS, required=True)
    parser.add_argument("--timing-stress", action="store_true")
    thresholds = parser.add_mutually_exclusive_group()
    thresholds.add_argument("--calibrate", action="store_true")
    thresholds.add_argument("--maximum-distance", type=float)
    args = parser.parse_args()
    report = evaluate(args.session, args.timing_stress)
    if args.calibrate:
        report["selective"] = selective_summary(report, calibrate(report))
    elif args.maximum_distance is not None:
        report["selective"] = selective_summary(report, args.maximum_distance)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
