"""Stress-test closed-set fusion with recorded TaL80 video and simulated sensors."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json
import subprocess
import sys

import numpy as np

from opensilence.echo import CARRIERS, CARRIER_GUARD, RATE, STEP, carrier_features
from opensilence.personal import PersonalCommands, trajectory
from opensilence.protocol import Header, Recording
from opensilence.recognition import fit_commands, normalize_text, validate_split
from opensilence.visual import VisualReader, file_frames

TRAIN = ("01fi", "02fe", "03mn", "04me")
VALIDATION = ("05ms", "06fe")
HOLDOUT = ("07me", "08me", "10me")
CLIPS = tuple(f"{i:03d}_xsil" for i in range(29, 37))
CONDITIONS = ("reference", "noisy", "reseated", "uncoupled", "off")
SOURCE = "ultrasuite-rsync.inf.ed.ac.uk::tal-corpus/TaL80/core"
MODALITIES = ("camera", "imu", "acoustic")
SPEED_OF_SOUND = 343.0
MOTION_RATE = 50


@dataclass(frozen=True)
class Take:
    camera: Recording
    times: np.ndarray
    motion: np.ndarray
    embedding: np.ndarray | None


def fetch(root, speaker):
    folder = root / speaker
    names = [f"{clip}.{suffix}" for clip, suffix in product(CLIPS, ("mp4", "txt"))]
    if not all((folder / name).is_file() for name in names):
        folder.mkdir(parents=True, exist_ok=True)
        includes = [f"--include={name}" for name in names]
        subprocess.run(["rsync", "-rt", "--timeout=25", *includes, "--exclude=*",
                        f"{SOURCE}/{speaker}/", str(folder) + "/"], check=True, stdout=sys.stderr)
    missing = [name for name in names if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"TaL80 {speaker} is missing {', '.join(missing)}")
    return folder


def recording(source, speaker, prompt, times, values):
    data = np.asarray(values, dtype=np.float32)
    header = Header(source, "features", [f"feature-{i}" for i in range(data.shape[1])], [],
                    speaker, "TaL80", prompt, "dataset", articulation="silent")
    return Recording(header, np.rint(np.asarray(times) * 1e9).astype(np.int64), data)


def observe(root, visual=None):
    import cv2

    takes = []
    prompts = {}
    for speaker in (*TRAIN, *VALIDATION, *HOLDOUT):
        folder = fetch(root, speaker)
        for clip in CLIPS:
            caption = (folder / f"{clip}.txt").read_text().splitlines()[0]
            text = normalize_text(caption)
            if prompts.setdefault(clip, text) != text:
                raise ValueError(f"TaL80 prompt does not match for {speaker}/{clip}")
            times, pixels, features, rois = [], [], [], []
            for timestamp, frame in file_frames(cv2, folder / f"{clip}.mp4", 0, 20):
                height, width = frame.shape[:2]
                size = min(height, width)
                region = cv2.getRectSubPix(frame, (size, size), (width * .5, height * .55))
                gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                pixels.append(cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA).ravel() / 255)
                if visual is not None:
                    rois.append(cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA))
                patch = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(float)
                mouth = patch[25:43, 18:46]
                cheeks = patch[26:44, [8, 9, 10, 53, 54, 55]]
                dark = np.maximum((.65 * np.mean(cheeks) - mouth) / 255, 0)
                # Two proxies for aperture and horizontal spread; these are not measured distances.
                distance = np.linspace(0, 1, mouth.shape[1]) - .5
                features.append([dark.mean(), (dark * distance**2).mean() * 12])
                times.append(timestamp)
            raw = np.asarray(features)
            motion = (raw - np.median(raw, axis=0)) * .12
            camera = recording("TaL80-mouth-video", speaker, clip, times, pixels)
            embedding = None
            if visual is not None:
                indices = visual.reader.resample(times, len(times))
                embedding = trajectory(visual.reader.encode(np.stack([rois[i] for i in indices])).numpy())
            takes.append(Take(camera, np.asarray(times), motion, embedding))
    if len(set(prompts.values())) != len(CLIPS):
        raise ValueError("shared TaL80 clips must represent distinct commands")
    return takes


def signal(take, grid, coupled):
    interpolated = np.stack([np.interp(grid, take.times, column) for column in take.motion.T], axis=1)
    tapered = np.pad(interpolated, ((2, 2), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(column, [1, 4, 6, 4, 1], mode="valid") / 16 for column in tapered.T], axis=1)
    return smooth if coupled else np.zeros_like(smooth)


def background(rng, times, axes):
    phase = rng.uniform(0, 2 * np.pi, axes)
    rate = rng.uniform(.3, 2.1, axes)
    return np.sin(2 * np.pi * times[:, None] * rate + phase)


def imu(take, condition, rng):
    if condition == "off":
        return None
    times = np.arange(0, take.times[-1], 1 / MOTION_RATE)
    driver = signal(take, times, condition != "uncoupled")
    velocity = np.gradient(driver, 1 / MOTION_RATE, axis=0)
    acceleration = np.gradient(velocity, 1 / MOTION_RATE, axis=0)
    # The weak translation is expressed in g and angular velocity in rad/s.
    linear = .02 / 9.80665 * (acceleration @ np.array([[.2, .7, .4], [.6, .2, -.3]]))
    angular = .5 * (velocity @ np.array([[.3, -.8, .1], [-.5, .1, .6]]))
    output = np.concatenate((linear, angular), axis=1)
    if condition == "reseated":
        orientation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        output = .55 * np.concatenate((linear @ orientation, angular @ orientation), axis=1)
    scale = .018 if condition in ("noisy", "uncoupled") else .002
    output += scale * (background(rng, times, 6) + .12 * rng.standard_normal(output.shape))
    head = take.camera.header
    return recording("simulated-ear-imu", head.speaker, head.prompt, times, output)


def acoustic(take, condition, rng):
    grid = np.arange(0, take.times[-1], STEP / RATE)
    driver = signal(take, grid, condition != "uncoupled")
    time = np.arange(STEP) / RATE
    tones = np.asarray(CARRIERS)
    reference = np.exp(2j * np.pi * tones[:, None] * time)
    direct_path = .13 + rng.uniform(-.008, .008)
    reflected_path = .25 + rng.uniform(-.010, .010)
    reflectivity = .002
    if condition == "reseated":
        reflected_path += .035
        reflectivity *= .4
        driver *= -.6
    moving_path = reflected_path + 2 * (driver @ np.array([.7, -.4]))
    moving_path += (.004 if condition in ("uncoupled", "noisy") else .0004) * background(rng, grid, 1)[:, 0]
    phase_per_metre = -2j * np.pi * tones / SPEED_OF_SOUND
    gain = np.array([1., .65, .42])
    phasors = gain * (.004 * np.exp(phase_per_metre * direct_path)
                      + reflectivity * np.exp(moving_path[:, None] * phase_per_metre))
    received = np.zeros((len(grid), STEP)) if condition == "off" else (phasors @ reference).real
    noise = .020 if condition == "noisy" else .0012
    received += noise * rng.standard_normal(received.shape)
    try:
        features, _ = carrier_features(received.ravel())
    except ValueError as err:
        if "weak carrier return" not in str(err):
            raise
        return None
    head = take.camera.header
    return recording("simulated-headphone-acoustic", head.speaker, head.prompt,
                     grid[CARRIER_GUARD:-CARRIER_GUARD], features)


def channels(takes, seed, condition, speakers):
    simulated = []
    for index, take in enumerate(takes):
        if take.camera.header.speaker not in speakers:
            continue
        seeds = np.random.SeedSequence([seed, index]).spawn(2)
        simulated.append((take.camera, imu(take, condition, np.random.default_rng(seeds[0])),
                          acoustic(take, condition, np.random.default_rng(seeds[1]))))
    return simulated


def normalize_distances(distances):
    return distances / max(float(distances.mean()), 1e-12)


def camera_distances(takes, *, learned):
    training = [take for take in takes if take.camera.header.speaker in TRAIN]
    evaluation = [take for take in takes if take.camera.header.speaker not in TRAIN]
    if learned:
        predictor = PersonalCommands([(take.camera.header.prompt, take.embedding) for take in training], matcher="dtw")
        vectors = [predictor.distances(take.embedding) for take in evaluation]
    else:
        predictor = fit_commands([take.camera for take in training])
        vectors = [predictor.distances(take.camera) for take in evaluation]
    labels = tuple(predictor.labels)
    scores = {(take.camera.header.speaker, take.camera.header.prompt): normalize_distances(vector)
              for take, vector in zip(evaluation, vectors, strict=True)}
    return labels, scores


def distance_rows(labels, models, takes, camera):
    rows = []
    for channels in takes:
        header = channels[0].header
        distances = [camera[(header.speaker, header.prompt)]]
        distances.extend(None if sample is None else normalize_distances(model.distances(sample))
                         for model, sample in zip(models, channels[1:], strict=True))
        rows.append((labels.index(header.prompt), distances))
    return rows


def score(rows, weights, fallback):
    correct = available = camera_fallback = 0
    for label, distances in rows:
        terms = [weight * row for weight, row in zip(weights, distances, strict=True)
                 if weight and row is not None]
        available += bool(terms)
        if terms:
            correct += int(np.argmin(sum(terms))) == label
        elif fallback:
            camera_fallback += 1
            correct += int(np.argmin(distances[0])) == label
    return {"correct": correct, "total": len(rows), "weighted_input_available": available,
            "camera_fallback": camera_fallback}


def run_variant(seed, cameras, models, validation, scenarios):
    labels, camera = cameras
    if any(model.labels != labels for model in models):
        raise ValueError("all modalities must have the same training prompts")
    validation_rows = distance_rows(labels, models, validation, camera)
    methods = {"camera": (1, 0, 0), "imu": (0, 1, 0), "acoustic": (0, 0, 1)}
    for method, limits in (("camera_imu", (4, 0)), ("camera_acoustic", (0, 4)), ("all", (4, 4))):
        grid = [(1 - (i + j) / 4, i / 4, j / 4) for i, j in product(*(range(n + 1) for n in limits))
                if i + j <= 4]
        methods[method] = max(grid, key=lambda w: (score(validation_rows, w, True)["correct"], w[0]))
    methods.update(camera_imu_equal=(.5, .5, 0), camera_acoustic_equal=(.5, 0, .5))
    results = {}
    for condition, cases in scenarios.items():
        rows = distance_rows(labels, models, cases, camera)
        results[condition] = {method: score(rows, weights, method not in MODALITIES)
                              for method, weights in methods.items()}
        results[condition]["sensor_present"] = {
            name: sum(ch[i] is not None for ch in cases) for i, name in enumerate(MODALITIES[1:], 1)
        }
    return {"seed": seed, "weights_camera_imu_acoustic": methods,
            "reference_validation_correct": {name: score(validation_rows, w, True)["correct"]
                                             for name, w in methods.items()},
            "holdout": results}


def evaluate(takes, seed, variants):
    training, validation, holdout = (channels(takes, seed, "reference", speakers)
                                     for speakers in (TRAIN, VALIDATION, HOLDOUT))
    train_camera, val_camera, test_camera = ([take[0] for take in split]
                                             for split in (training, validation, holdout))
    validate_split(train_camera, val_camera, "speaker")
    validate_split(train_camera, test_camera, "speaker")
    validate_split(val_camera, test_camera, "speaker")
    if any(channel is None for take in training for channel in take):
        raise ValueError("reference training requires both simulated channels")
    models = [fit_commands(list(channel)) for channel in zip(*(take[1:] for take in training), strict=True)]
    scenarios = {condition: holdout if condition == "reference" else channels(takes, seed, condition, HOLDOUT)
                 for condition in CONDITIONS}
    return {name: run_variant(seed, camera, models, validation, scenarios) for name, camera in variants.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/headphone-simulation/tal80"))
    parser.add_argument("--seed", type=int, action="append", help="repeat to evaluate multiple independent sensor seeds")
    parser.add_argument("--learned-camera", action="store_true", help="also compare Auto-AVSR trajectories and DTW")
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if any(seed < 0 for seed in (args.seed or [])):
        parser.error("--seed must be nonnegative")
    visual = VisualReader(args.runtime, beam=12, encoder_device=args.encoder_device) if args.learned_camera else None
    takes = observe(args.data, visual)
    variants = {"pixels": camera_distances(takes, learned=False)}
    if args.learned_camera:
        variants["learned"] = camera_distances(takes, learned=True)
    trials = [evaluate(takes, seed, variants) for seed in (args.seed or [27, 41, 73])]
    report = {
        "scope": "Closed-set phrase retrieval with recorded camera and synthetic IMU and acoustic channels derived from video.",
        "hardware_measurements": False,
        "limitations": "Sensor units are modeled. Both channels share camera-derived articulation and a synchronous timebase. "
                       "Noise and fixtures are uncalibrated. No microphone route, AirPods response, or latency was measured.",
        "source": "https://ultrasuite.github.io/data/tal_corpus/",
        "data_license": "CC BY-NC 4.0",
        "classes": list(CLIPS),
        "train_speakers": list(TRAIN),
        "validation_speakers": list(VALIDATION),
        "holdout_speakers": list(HOLDOUT),
        "takes": {"train": len(TRAIN) * len(CLIPS), "validation": len(VALIDATION) * len(CLIPS),
                  "holdout": len(HOLDOUT) * len(CLIPS)},
        "balanced_chance": 1 / len(CLIPS),
        "selection": "Calibrated weights use reference validation speakers on a 0.25 grid, with ties favoring camera weight. "
                     "Equal-weight pairs are controls.",
        "conditions": {
            "reference": "Assumed mouth coupling, static placement, low background motion and receiver noise.",
            "noisy": "Larger unrelated device motion, path variation and receiver noise.",
            "reseated": "Rotated IMU axes and reduced coupling. Offset acoustic path and weaker reflection.",
            "uncoupled": "Background motion and active carriers remain present; neither sensor receives the mouth driver.",
            "off": "IMU disconnected. Acoustic receiver has noise only and its carrier quality check handles rejection.",
        },
        "trials": [trial["pixels"] for trial in trials],
    }
    if args.learned_camera:
        report["learned_camera"] = {
            "input": "The same lower-face recordings, using a fixed 96 pixel grayscale crop and 25 fps sampling.",
            "matcher": "Auto-AVSR normalized trajectories with banded DTW from Personal Commands.",
            "encoder_device": args.encoder_device,
            "trials": [trial["learned"] for trial in trials],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
