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

    def predict(self, camera, sensor=None):
        labels = self.camera.labels
        video = self.camera.distances(camera)
        video_pick = labels[int(np.argmin(video))]
        if sensor is None:
            return {"prediction": video_pick, "video": video_pick, "sensor": None}
        if metadata(camera) != metadata(sensor):
            raise ValueError("sensor recording does not match the camera take")
        other = self.sensor.distances(sensor)
        scaled = (1 - self.sensor_weight) * video / max(float(video.mean()), 1e-12)
        scaled += self.sensor_weight * other / max(float(other.mean()), 1e-12)
        return {"prediction": labels[int(np.argmin(scaled))],
                "video": video_pick, "sensor": labels[int(np.argmin(other))]}

    def save(self, root):
        root.mkdir()
        self.camera.save(root / "video.npz")
        self.sensor.save(root / "sensor.npz")
        (root / "settings.json").write_text(json.dumps({"sensor_weight": self.sensor_weight}))

    @classmethod
    def load(cls, root):
        camera = CommandModel.load(root / "video.npz")
        sensor = CommandModel.load(root / "sensor.npz")
        if camera.labels != sensor.labels:
            raise ValueError("camera and sensor models have different class labels")
        weight = json.loads((root / "settings.json").read_text())["sensor_weight"]
        if type(weight) not in (int, float) or not 0 <= weight <= 1:
            raise ValueError("invalid sensor weight")
        return cls(camera, sensor, weight)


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
    predict = commands.add_parser("predict")
    predict.add_argument("model", type=Path)
    predict.add_argument("camera", type=Path)
    predict.add_argument("sensor", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        if args.command == "fit":
            train = pairs(args.train)
            model = fit_fusion(train)
            if args.validation:
                validation = pairs(args.validation)
                validate_fusion_split(train, validation, args.split_by)
                model = calibrate(model, validation)
            model.save(args.model)
            result = {"classes": model.camera.labels, "model": str(args.model),
                      "sensor_weight": model.sensor_weight}
        elif args.command == "benchmark":
            result = evaluate_fusion(pairs(args.train), pairs(args.test), args.split_by,
                                     pairs(args.validation) if args.validation else None)
        else:
            model = FusionModel.load(args.model)
            result = model.predict(read_recording(args.camera),
                                   read_recording(args.sensor) if args.sensor else None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"opensilence: {exc}\n")


if __name__ == "__main__":
    main()
