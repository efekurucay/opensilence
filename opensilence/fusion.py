"""Late fusion of camera and a second sensor for bounded silent commands."""

from dataclasses import dataclass
import argparse
import json
from pathlib import Path

import numpy as np

from .protocol import read_recording
from .recognition import CommandModel, fit_commands, validate_split


def metadata(recording):
    h = recording.header
    return h.speaker, h.session, h.prompt, h.articulation


def blend(video, sensor, weight):
    return ((1 - weight) * video / max(float(video.mean()), 1e-12)
            + weight * sensor / max(float(sensor.mean()), 1e-12))


def pairs(root):
    cameras = {file.relative_to(root / "video"): file
               for file in (root / "video").rglob("*.jsonl")}
    sensors = {file.relative_to(root / "sensor"): file
               for file in (root / "sensor").rglob("*.jsonl")}
    if not cameras or cameras.keys() != sensors.keys():
        raise ValueError("video/ and sensor/ must contain matching recording paths")
    result = []
    for name in sorted(cameras):
        camera, sensor = read_recording(cameras[name]), read_recording(sensors[name])
        if metadata(camera) != metadata(sensor):
            raise ValueError(f"{name}: paired recordings disagree on speaker, session or prompt")
        result.append((camera, sensor))
    return result


@dataclass(frozen=True)
class FusionModel:
    camera: CommandModel
    sensor: CommandModel
    sensor_weight: float = 0.5
    thresholds: dict[str, float] | None = None

    def distances(self, camera, sensor=None):
        video = self.camera.distances(camera)
        if sensor is None:
            return {"video": video}
        if metadata(camera) != metadata(sensor):
            raise ValueError("sensor recording does not match the camera take")
        other = self.sensor.distances(sensor)
        return {"video": video, "sensor": other, "prediction": blend(video, other, self.sensor_weight)}

    def ranked(self, distances):
        first, second = np.argsort(distances, kind="stable")[:2]
        margin = (distances[second] - distances[first]) / max(float(distances[second]), 1e-12)
        return self.camera.labels[first], float(margin)

    def predict(self, camera, sensor=None):
        picks = {}
        for channel, distances in self.distances(camera, sensor).items():
            label, margin = self.ranked(distances)
            picks[channel] = label if self.thresholds is None or margin > self.thresholds[channel] else None
        if sensor is None:
            picks.update(prediction=picks["video"], sensor=None)
        return picks

    def save(self, root):
        root.mkdir()
        self.camera.save(root / "video.npz")
        self.sensor.save(root / "sensor.npz")
        config = {"sensor_weight": self.sensor_weight}
        if self.thresholds is not None:
            config["thresholds"] = self.thresholds
        (root / "settings.json").write_text(json.dumps(config))

    @classmethod
    def load(cls, root):
        camera = CommandModel.load(root / "video.npz")
        sensor = CommandModel.load(root / "sensor.npz")
        if camera.labels != sensor.labels:
            raise ValueError("camera and sensor models have different class labels")
        config = json.loads((root / "settings.json").read_text())
        weight = config["sensor_weight"]
        if type(weight) not in (int, float) or not 0 <= weight <= 1:
            raise ValueError("invalid sensor weight")
        cutoffs = config.get("thresholds")
        if cutoffs is not None and (not isinstance(cutoffs, dict)
                or set(cutoffs) != {"video", "sensor", "prediction"}
                or any(type(value) not in (int, float) or not 0 <= value <= 1
                       for value in cutoffs.values())):
            raise ValueError("invalid confidence thresholds")
        return cls(camera, sensor, weight, cutoffs)


def fit_fusion(train):
    camera, sensor = zip(*train, strict=True)
    return FusionModel(fit_commands(camera), fit_commands(sensor))


def validate_fusion_split(train, test, split_by):
    for modality in (0, 1):
        validate_split([pair[modality] for pair in train],
                       [pair[modality] for pair in test], split_by)


def score_fusion(model, test):
    counts = {"video": 0, "sensor": 0, "prediction": 0}
    for camera, sensor in test:
        expected = camera.header.prompt
        if expected not in model.camera.labels:
            raise ValueError(f"unseen test label: {expected}")
        for key, label in model.predict(camera, sensor).items():
            counts[key] += label == expected
    return {"video": counts["video"] / len(test),
            "sensor": counts["sensor"] / len(test),
            "fusion": counts["prediction"] / len(test)}


def calibrate(model, validation):
    candidates = [FusionModel(model.camera, model.sensor, w) for w in (0, .25, .5, .75, 1)]
    return max(candidates, key=lambda candidate: score_fusion(candidate, validation)["fusion"])


def evaluate_fusion(train, test, split_by, validation=None):
    validate_fusion_split(train, test, split_by)
    model = fit_fusion(train)
    if validation is not None:
        validate_fusion_split(train, validation, split_by)
        validate_fusion_split(validation, test, split_by)
        model = calibrate(model, validation)
    return {"train": len(train), "test": len(test), "split_by": split_by,
            "sensor_weight": model.sensor_weight, "accuracy": score_fusion(model, test)}


def is_registered(recording, labels):
    return recording.header.articulation != "control" and recording.header.prompt in labels


def select_margin(rows, max_false_accept_rate):
    positives = [margin for label, expected, margin in rows if label == expected]
    negatives = [margin for _, expected, margin in rows if expected is None]
    if not negatives or all(expected is None for _, expected, _ in rows):
        raise ValueError("validation requires both registered commands and control or unregistered takes")
    candidates = sorted({0, 1, *positives, *negatives})
    allowed = len(negatives) * max_false_accept_rate
    best = None
    for margin in candidates:
        hits = sum(value > margin for value in positives)
        false_accepts = sum(value > margin for value in negatives)
        if false_accepts <= allowed:
            score = (hits, -false_accepts)
            if best is None or score > best[0]:
                best = score, margin
    return best


def calibrate_open_set(model, validation, max_false_accept_rate):
    if not 0 <= max_false_accept_rate < 1:
        raise ValueError("maximum false accept rate must be in [0, 1)")
    ranked = []
    for camera, sensor in validation:
        distances = model.distances(camera, sensor)
        expected = camera.header.prompt if is_registered(camera, model.camera.labels) else None
        ranked.append((expected, distances))

    def threshold(scores):
        candidates = ((model.ranked(values), expected) for expected, values in scores)
        rows = [(label, expected, margin) for (label, margin), expected in candidates]
        return select_margin(rows, max_false_accept_rate)

    _, camera_threshold = threshold((label, v["video"]) for label, v in ranked)
    _, sensor_threshold = threshold((label, v["sensor"]) for label, v in ranked)
    chosen = None
    for weight in (0, .25, .5, .75, 1):
        combined = ((label, blend(v["video"], v["sensor"], weight)) for label, v in ranked)
        score, margin = threshold(combined)
        if chosen is None or score > chosen[0]:
            chosen = score, weight, margin
    _, weight, margin = chosen
    return FusionModel(model.camera, model.sensor, weight,
                       {"video": camera_threshold, "sensor": sensor_threshold, "prediction": margin})


def fit_open_set_fusion(train, validation, split_by, max_false_accept_rate=.1):
    if not validation:
        raise ValueError("open-set fusion requires separate validation recordings")
    known = [pair for pair in train if pair[0].header.articulation != "control"]
    if not known:
        raise ValueError("enrollment requires registered commands")
    validate_fusion_split(train, validation, split_by)
    return calibrate_open_set(fit_fusion(known), validation, max_false_accept_rate)


def evaluate_open_set_fusion(train, test, split_by, validation, max_false_accept_rate=.1):
    model = fit_open_set_fusion(train, validation, split_by, max_false_accept_rate)
    validate_fusion_split(train, test, split_by)
    validate_fusion_split(validation, test, split_by)
    channels = {"video": "camera", "sensor": "sensor", "prediction": "fusion"}
    stats = {channel: dict(correct=0, wrong=0, rejected_known=0, unknown_accepted=0)
             for channel in channels.values()}
    known = unknown = 0
    for camera, sensor in test:
        registered = is_registered(camera, model.camera.labels)
        known += registered
        unknown += not registered
        for channel, predicted in model.predict(camera, sensor).items():
            totals = stats[channels[channel]]
            if not registered:
                totals["unknown_accepted"] += predicted is not None
            elif predicted is None:
                totals["rejected_known"] += 1
            else:
                totals["correct" if predicted == camera.header.prompt else "wrong"] += 1
    if not known or not unknown:
        raise ValueError("test requires both registered commands and control or unregistered takes")
    return {"train": len(train), "validation": len(validation), "test": len(test), "split_by": split_by,
            "known": known, "unknown": unknown, "sensor_weight": model.sensor_weight,
            "thresholds": model.thresholds, "counts": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("train", type=Path)
    fit.add_argument("model", type=Path)
    score = commands.add_parser("benchmark")
    score.add_argument("train", type=Path)
    score.add_argument("test", type=Path)
    for command in (fit, score):
        command.add_argument("--split-by", choices=("speaker", "session"), default="session")
        command.add_argument("--validation", type=Path)
        command.add_argument("--open-set", action="store_true",
                             help="calibrate abstention on independent registered and unknown takes")
        command.add_argument("--max-false-accept-rate", type=float, default=.1,
                             help="maximum fraction of unknown validation takes accepted in open-set mode")
    predict = commands.add_parser("predict")
    predict.add_argument("model", type=Path)
    predict.add_argument("camera", type=Path)
    predict.add_argument("sensor", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        if args.command == "fit":
            train = pairs(args.train)
            if args.open_set:
                model = fit_open_set_fusion(train, pairs(args.validation) if args.validation else None,
                                            args.split_by, args.max_false_accept_rate)
            else:
                model = fit_fusion(train)
            if args.validation and not args.open_set:
                validation = pairs(args.validation)
                validate_fusion_split(train, validation, args.split_by)
                model = calibrate(model, validation)
            model.save(args.model)
            result = {"classes": model.camera.labels, "model": str(args.model),
                      "sensor_weight": model.sensor_weight}
            if model.thresholds is not None:
                result["thresholds"] = model.thresholds
        elif args.command == "benchmark":
            train, test = pairs(args.train), pairs(args.test)
            validation = pairs(args.validation) if args.validation else None
            if args.open_set:
                result = evaluate_open_set_fusion(train, test, args.split_by, validation,
                                                 args.max_false_accept_rate)
            else:
                result = evaluate_fusion(train, test, args.split_by, validation)
        else:
            model = FusionModel.load(args.model)
            result = model.predict(read_recording(args.camera),
                                   read_recording(args.sensor) if args.sensor else None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"opensilence: {exc}\n")


if __name__ == "__main__":
    main()
