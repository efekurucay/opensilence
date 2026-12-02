"""Learn a closed set of commands from local camera or video examples."""

import argparse
from collections import Counter
from functools import partial
import json
import math
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np

from .visual import InsufficientVideo, VisualReader, camera_loop, file_frames

STEPS = 32
TIMING_TOLERANCE = 4
DTW_BAND = 7
MATCHERS = ("shift", "dtw")


def trajectory(embedding):
    positions = np.linspace(0, len(embedding) - 1, STEPS)
    left = positions.astype(int)
    right = np.minimum(left + 1, len(embedding) - 1)
    weight = (positions - left).astype(np.float32)[:, None]
    frames = embedding[left] * (1 - weight) + embedding[right] * weight
    return frames / np.maximum(np.linalg.norm(frames, axis=1, keepdims=True), 1e-12)


def extract(reader, frames):
    return encode(reader, reader.prepare(frames))


def encode(reader, prepared):
    rois, count, found = prepared
    features = trajectory(reader.reader.encode(rois).numpy())
    return features, {"frames": count, "face_frames": found, "input": "video-only"}


def load_examples(folder, field="trajectory"):
    samples = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as take:
            if field == "trajectory" or field in take:
                samples.append((take["label"].item(), take[field]))
    return samples


def command_counts(folder):
    counts = Counter()
    for path in folder.glob("*.npz"):
        with np.load(path, allow_pickle=False) as take:
            counts[take["label"].item()] += 1
    return counts


class PersonalCommands:
    def __init__(self, samples, matcher="shift"):
        if matcher not in MATCHERS:
            raise ValueError("unknown command matcher")
        self.matcher = matcher
        samples = sorted(samples, key=lambda sample: sample[0])
        self.labels, self.starts = np.unique([label for label, _ in samples], return_index=True)
        if len(self.labels) < 2:
            raise ValueError("record examples of at least two different commands")
        features = [sample[1] for sample in samples]
        width = features[0].shape[-1] if features[0].ndim == 2 else 0
        if not width or any(frame.shape != (STEPS, width) or not np.isfinite(frame).all()
                            for frame in features):
            raise ValueError("examples must contain matching, finite visual trajectories")
        self.templates = np.stack(features)

    @classmethod
    def load(cls, folder, field="trajectory", matcher="shift"):
        return cls(load_examples(folder, field), matcher)

    def distances(self, sample, tolerance=TIMING_TOLERANCE):
        if sample.shape != self.templates.shape[1:] or not np.isfinite(sample).all():
            raise ValueError("sample must match the example feature shape and be finite")
        if self.matcher == "dtw":
            distances = banded_trajectory_distances(self.templates, sample, DTW_BAND)
            return np.minimum.reduceat(distances, self.starts)
        similarities = []
        # Compare only overlapping frames so a late start does not repeat a boundary frame.
        for shift in range(-tolerance, tolerance + 1):
            templates = self.templates[:, max(0, shift):min(STEPS, STEPS + shift)]
            query = sample[max(0, -shift):min(STEPS, STEPS - shift)]
            similarities.append(np.einsum("ntd,td->n", templates, query) / len(query))
        distances = np.clip(1 - np.max(similarities, axis=0), 0, 2)
        return np.minimum.reduceat(distances, self.starts)

    def predict(self, sample, minimum_margin=0, maximum_distance=2):
        return self.rank(self.distances(sample), minimum_margin, maximum_distance)

    def rank(self, scores, minimum_margin, maximum_distance):
        best, runner_up = np.argsort(scores, kind="stable")[:2]
        margin = float(scores[runner_up] - scores[best])
        candidate = str(self.labels[best])
        distance = float(scores[best])
        accepted = margin > minimum_margin and distance <= maximum_distance
        return {"text": candidate if accepted else "", "candidate": candidate,
                "accepted": accepted, "margin": margin, "distance": distance}


def banded_trajectory_distances(templates, query, band):
    """Minimize accumulated cosine cost with bounded local tempo changes."""
    steps = len(query)
    costs = np.clip(1 - templates @ query.T, 0, 2).transpose(1, 2, 0)
    path = np.full((steps + 1, steps + 1, len(templates)), np.inf, dtype=costs.dtype)
    path[0, 0] = 0
    for i in range(1, steps + 1):
        for j in range(max(1, i - band), min(steps, i + band) + 1):
            cost = costs[i - 1, j - 1]
            # A diagonal consumes two frames, so all full paths have the same total weight.
            path[i, j] = cost + np.minimum(np.minimum(path[i - 1, j], path[i, j - 1]),
                                           path[i - 1, j - 1] + cost)
    return path[-1, -1] / (2 * steps)


class CommandReader:
    def __init__(self, visual, action, learning):
        self.visual = visual
        self.cv = visual.cv
        self.resize = visual.resize
        self.take = visual.take
        self.action = action
        self.learning = learning

    def view(self, prepare, paired):
        try:
            return encode(self.visual, prepare())
        except InsufficientVideo:
            if not paired or self.learning:
                raise
            return None, {}

    def read(self, frames, side_frames=None):
        front = partial(self.visual.prepare, frames)
        side = None if side_frames is None else partial(self.visual.prepare, side_frames)
        return self.recognize(front, side)

    def finish(self, take, other=None, *, side_usable=True):
        if not side_usable and self.learning:
            raise InsufficientVideo("the second camera did not cover the take")
        return self.recognize(take.prepare, None if other is None else other.prepare, side_usable)

    def recognize(self, front, side=None, side_usable=True):
        started = time.perf_counter()
        paired = side is not None
        features, metadata = self.view(front, paired)
        if paired:
            side_features, other = self.view(side, paired) if side_usable else (None, {})
            result = self.action(features, side_features)
            metadata = {"front": metadata, "side": other, "input": "video-only"}
        else:
            result = self.action(features)
        return {**result, **metadata,
                "processing_seconds": round(time.perf_counter() - started, 3)}


def save_example(folder, label, features, side=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex}.npz"
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
        try:
            arrays = {"trajectory": features}
            if side is not None:
                arrays["side"] = side
            np.savez_compressed(stream, label=label, **arrays)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def predict_views(front_model, side_model, front, side, side_weight, margin, maximum):
    if not np.array_equal(front_model.labels, side_model.labels):
        raise ValueError("record a two-view example for every command before using two views")
    if front is None and side is None:
        raise InsufficientVideo("could not track the face in either view")
    if front is None:
        return {**side_model.predict(side, margin, maximum), "views": ["side"]}
    if side is None:
        return {**front_model.predict(front, margin, maximum), "views": ["front"]}
    scores = (1 - side_weight) * front_model.distances(front)
    scores += side_weight * side_model.distances(side)
    return {**front_model.rank(scores, margin, maximum), "views": ["front", "side"]}


def select_distance(known, unknown):
    if not known or not unknown:
        raise ValueError("calibration requires both registered and unrelated takes")
    distances = sorted({0, 2, *(value for value in known + unknown if value is not None)})
    thresholds = [0, *((a + b) / 2 for a, b in zip(distances, distances[1:])), 2]

    def score(threshold):
        correct = sum(value is not None and value <= threshold for value in known)
        false_accepts = sum(value is not None and value <= threshold for value in unknown)
        return correct * len(unknown) - false_accepts * len(known)

    return max(thresholds, key=score)


def calibrate_examples(training, known, unknown, matcher="shift"):
    if len({path.resolve() for path in (training, known, unknown)}) != 3:
        raise ValueError("choose three different enrollment and calibration folders")
    model = PersonalCommands.load(training, matcher=matcher)
    positives = load_examples(known)
    negatives = load_examples(unknown)
    if {label for label, _ in positives} != set(model.labels):
        raise ValueError("the registered calibration folder needs a fresh take of each command")

    def distance(result):
        return result["distance"] if result["accepted"] else None

    matched = [model.predict(sample) for _, sample in positives]
    known_distances = [
        distance(result) if result["text"] == label else None
        for (label, _), result in zip(positives, matched, strict=True)
    ]
    unknown_distances = [distance(model.predict(sample)) for _, sample in negatives]
    threshold = select_distance(known_distances, unknown_distances)
    return {
        "maximum_distance": threshold,
        "registered_takes": len(known_distances),
        "registered_correct_and_accepted": sum(value is not None and value <= threshold
                                                for value in known_distances),
        "unregistered_takes": len(unknown_distances),
        "unregistered_accepted": sum(value is not None and value <= threshold
                                     for value in unknown_distances),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    commands = parser.add_subparsers(dest="mode", required=True)
    calibration = commands.add_parser("calibrate")
    calibration.add_argument("examples", type=Path)
    calibration.add_argument("known", type=Path)
    calibration.add_argument("unregistered", type=Path)
    calibration.add_argument("--matcher", choices=MATCHERS, default="shift")
    for mode in ("record", "learn-video", "camera", "file"):
        command = commands.add_parser(mode)
        command.add_argument("examples", type=Path)
        command.add_argument("--seconds", type=float, default=8)
        if mode in ("record", "learn-video"):
            command.add_argument("--label", required=True)
        else:
            command.add_argument("--matcher", choices=MATCHERS, default="shift")
            command.add_argument("--minimum-margin", type=float, default=0)
            command.add_argument("--maximum-distance", type=float, default=2)
            command.add_argument("--side-weight", type=float, default=0.5)
        if mode in ("record", "camera"):
            command.add_argument("--device", type=int, default=0)
            command.add_argument("--side-device", type=int)
        else:
            command.add_argument("video", type=Path)
            command.add_argument("--start", type=float, default=0)
            command.add_argument("--side-video", type=Path)
            command.add_argument("--side-start", type=float, default=0)
    args = parser.parse_args()
    if args.mode == "calibrate":
        try:
            print(json.dumps(calibrate_examples(args.examples, args.known, args.unregistered, args.matcher)))
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(2, f"opensilence: {exc}\n")
        return
    if not 0.5 <= args.seconds <= 12:
        parser.error("--seconds must be between 0.5 and 12")
    if hasattr(args, "start") and (not math.isfinite(args.start) or args.start < 0):
        parser.error("--start must be finite and nonnegative")
    if hasattr(args, "side_start") and (not math.isfinite(args.side_start) or args.side_start < 0):
        parser.error("--side-start must be finite and nonnegative")
    if hasattr(args, "side_weight") and not 0 <= args.side_weight <= 1:
        parser.error("--side-weight must be between 0 and 1")
    if hasattr(args, "side_device") and args.side_device is not None and args.side_device == args.device:
        parser.error("--side-device must select a different camera")
    try:
        learning = args.mode in ("record", "learn-video")
        if learning and not args.label.strip():
            raise ValueError("--label must contain visible text")
        if not learning and not (0 <= args.minimum_margin <= 2 and 0 <= args.maximum_distance <= 2):
            raise ValueError("distance and margin thresholds must be between 0 and 2")
        live = args.mode in ("record", "camera")
        paired = args.side_device is not None if live else args.side_video is not None
        if learning:
            label = args.label.strip()

            def action(features, side=None):
                path = save_example(args.examples, label, features, side)
                return {"text": label, "saved": str(path), "views": ["front", "side"] if paired else ["front"]}
        else:
            model = PersonalCommands.load(args.examples, matcher=args.matcher)
            side_model = PersonalCommands.load(args.examples, "side", args.matcher) if paired else None

            def action(features, side=None):
                if paired:
                    return predict_views(model, side_model, features, side, args.side_weight,
                                         args.minimum_margin, args.maximum_distance)
                return model.predict(features, args.minimum_margin, args.maximum_distance)

        reader = CommandReader(VisualReader(args.runtime, beam=1, encoder_device=args.encoder_device),
                               action, learning)
        if live:
            camera_loop(reader, args.device, args.seconds, args.side_device)
        else:
            front = file_frames(reader.cv, args.video, args.start, args.seconds)
            side = file_frames(reader.cv, args.side_video, args.side_start, args.seconds) if paired else None
            result = reader.read(front, side)
            print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError, ModuleNotFoundError) as exc:
        parser.exit(2, f"opensilence: {exc}\n")


if __name__ == "__main__":
    main()
