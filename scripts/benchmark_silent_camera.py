"""Evaluate camera-only one-shot matching on the TaL silent speech corpus.

Run with the visual runtime's Python after installing its model and sentencepiece.
Pass --download to fetch only the required .txt and .mp4 assets with rsync.
The benchmark emits aggregate JSON and keeps video in its local input directory.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from opensilence.personal import PersonalCommands, STEPS, banded_trajectory_distances, select_distance, trajectory
from opensilence.visual import VisualReader, file_frames

TAL = "ultrasuite-rsync.inf.ed.ac.uk::tal-corpus"
DAYS = ("day1_no_vid_sync", "day6")
SPEAKERS = ("01fi", "02fe", "03mn", "04me", "05ms", "06fe", "07me", "08me", "09fe", "10me", "11fe", "12me")


@dataclass(frozen=True)
class Variant:
    name: str
    band: int = 0
    weight: float = 0
    pooled: bool = False


VARIANTS = (
    Variant("shift"),
    Variant("dtw-4", band=4, weight=1),
    Variant("dtw-7", band=7, weight=1),
    Variant("blend-dtw-4", band=4, weight=0.5),
    Variant("blend-dtw-7", band=7, weight=0.5),
    Variant("blend-pool", weight=0.5, pooled=True),
)


def assets(root, dataset, member, extension, *, download, stems=()):
    folder = root / dataset / member
    folder.mkdir(parents=True, exist_ok=True)
    patterns = [f"{stem}.{extension}" for stem in stems]
    if not patterns:
        patterns = [f"*_xsil.{extension}"]
        if dataset == "TaL80":
            patterns.append(f"*_sil.{extension}")
    if download:
        source = f"{TAL}/{dataset}/core/{member}"
        subprocess.run(
            ["rsync", "-rt", "--contimeout=10", "--timeout=60"]
            + [f"{source}/{pattern}" for pattern in patterns] + [str(folder)],
            check=True, stdout=sys.stderr,
        )
    return folder


def labels(folder):
    return {path.read_text().splitlines()[0].casefold().strip(): path.stem
            for path in sorted(folder.glob("*sil.txt"))}


def lower_face(visual, path):
    # TaL videos contain the lower face only. Use the same fixed geometry on both datasets.
    cv = visual.cv
    scale = 0.225
    affine = np.float32([[scale, 0, 48 - scale * 160], [0, scale, 48 - scale * 111]])
    camera = cv.VideoCapture(str(path))
    try:
        fps = camera.get(cv.CAP_PROP_FPS)
        frames = camera.get(cv.CAP_PROP_FRAME_COUNT)
    finally:
        camera.release()
    if fps <= 0:
        raise ValueError(f"No usable video at {path}")
    times, crops = [], []
    for elapsed, frame in file_frames(cv, path, 0, frames / fps):
        if frame.shape[:2] != (240, 320):
            raise ValueError(f"Unexpected TaL lower-face dimensions at {path}")
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        crops.append(cv.warpAffine(gray, affine, (96, 96), flags=cv.INTER_AREA,
                                   borderMode=cv.BORDER_REFLECT_101))
        times.append(elapsed)
    indices = visual.reader.resample(times, len(times))
    return np.asarray(crops)[indices]


def features(visual, root, dataset, member, prompts, *, download):
    folder = assets(root, dataset, member, "mp4", download=download, stems=prompts.values())
    embedding_cache = root / "embeddings" / dataset / member
    embedding_cache.mkdir(parents=True, exist_ok=True)
    embeddings = {}
    for label, stem in prompts.items():
        video = folder / f"{stem}.mp4"
        if not video.is_file():
            continue
        target = embedding_cache / f"{stem}.npy"
        if not target.is_file():
            try:
                frames = lower_face(visual, video)
            except ValueError as error:
                print(error, file=sys.stderr)
                continue
            if len(frames) < 10:
                continue
            np.save(target, trajectory(visual.reader.encode(frames).numpy()), allow_pickle=False)
        embeddings[label] = np.load(target, allow_pickle=False)
    print(f"{dataset}/{member} encoded {len(embeddings)}/{len(prompts)}", file=sys.stderr, flush=True)
    return embeddings


def pooled(values):
    chunks = values.reshape(*values.shape[:-2], 4, STEPS // 4, values.shape[-1]).mean(axis=-2)
    return chunks / np.maximum(np.linalg.norm(chunks, axis=-1, keepdims=True), 1e-12)


def variant_distances(model, query, variant):
    if not variant.weight:
        return model.distances(query)
    if variant.pooled:
        secondary = np.clip(1 - np.einsum("ntd,td->n", pooled(model.templates), pooled(query)) / 4, 0, 2)
    else:
        secondary = banded_trajectory_distances(model.templates, query, variant.band)
    secondary = np.minimum.reduceat(secondary, model.starts)
    if variant.weight == 1:
        return secondary
    return (1 - variant.weight) * model.distances(query) + variant.weight * secondary


def warp(query, direction):
    normalized = np.linspace(0, 1, len(query))
    positions = (len(query) - 1) * (normalized + direction * 0.13 * np.sin(2 * np.pi * normalized))
    left = positions.astype(int)
    right = np.minimum(left + 1, len(query) - 1)
    blended = query[left] + (positions - left)[:, None] * (query[right] - query[left])
    return blended / np.maximum(np.linalg.norm(blended, axis=-1, keepdims=True), 1e-12)


def records(model, queries, expected, variant, direction=0):
    observations = []
    for label in expected:
        if label not in queries:
            observations.append((False, None))
            continue
        query = queries[label]
        if direction:
            query = warp(query, direction)
        scores = variant_distances(model, query, variant)
        result = model.rank(scores, 0, 2)
        observations.append((result["candidate"] == label,
                             result["distance"] if result["accepted"] else None))
    return observations


def counts(observations, threshold=None):
    return {
        "takes": len(observations),
        "top1": sum(correct for correct, _ in observations),
        "correct_accepted": sum(correct and distance is not None and distance <= threshold
                                for correct, distance in observations) if threshold is not None else None,
    }


def select_variant(model, queries, positives, negatives):
    results = {}
    for variant in VARIANTS:
        clean = records(model, queries, positives, variant)
        unknown = records(model, queries, negatives, variant)
        threshold = select_distance([score if correct else None for correct, score in clean],
                                    [score for _, score in unknown])
        stress = [counts(records(model, queries, positives, variant, direction))
                  for direction in (-1, 1)]
        results[variant.name] = {
            "clean": counts(clean, threshold),
            "simulated_local_tempo_top1": [test["top1"] for test in stress],
            "unregistered_takes": len(unknown),
            "unregistered_accepted": sum(score is not None and score <= threshold for _, score in unknown),
            "maximum_distance": threshold,
        }
    def rank(variant):
        result = results[variant.name]
        return result["clean"]["top1"], sum(result["simulated_local_tempo_top1"])
    return max(VARIANTS, key=rank), results


def dev_split(visual, root, *, download):
    left, right = [labels(assets(root, "TaL1", day, "txt", download=download)) for day in DAYS]
    if len(left) != 26 or left.keys() != right.keys():
        raise ValueError("Expected 26 matched TaL1 silent prompts across Day 1 and Day 6")
    positives = list(left)[6:]
    negatives = list(left)[:6]
    enrolled = features(visual, root, "TaL1", DAYS[0], {key: left[key] for key in positives}, download=download)
    queries = features(visual, root, "TaL1", DAYS[1], right, download=download)
    return PersonalCommands(enrolled.items()), queries, positives, negatives


def cross_speaker_plan(root, *, download):
    metadata = {
        speaker: labels(assets(root, "TaL80", speaker, "txt", download=download))
        for speaker in SPEAKERS
    }
    if any(len(value) != 17 for value in metadata.values()):
        raise ValueError("Expected 17 silent prompts for each selected TaL80 speaker")
    shared = set.intersection(*(set(value) for value in metadata.values()))
    if len(shared) != 8:
        raise ValueError("Expected eight common TaL80 prompts")
    first, second, *held = SPEAKERS
    extra = [(key, value) for key, value in metadata[second].items() if key not in metadata[first]]
    support = {first: metadata[first], second: dict(extra[:3])}
    enrolled = metadata[first].keys() | support[second].keys()
    if len(enrolled) != 20:
        raise ValueError("Expected 20 different TaL80 enrollment labels")
    tests = {}
    for speaker in held:
        unknown = [key for key in metadata[speaker] if key not in enrolled][:3]
        if len(unknown) != 3:
            raise ValueError(f"Expected three unregistered prompts for {speaker}")
        tests[speaker] = {key: stem for key, stem in metadata[speaker].items() if key in shared or key in unknown}
    return support, tests, sorted(shared)


def cross_speaker(visual, root, chosen, development, *, download):
    support, tests, shared = cross_speaker_plan(root, download=download)
    enrolled = {}
    for speaker, prompts in support.items():
        enrolled.update(features(visual, root, "TaL80", speaker, prompts, download=download))
    models = {
        "20_enrolled_labels": PersonalCommands(enrolled.items()),
        "8_enrolled_labels": PersonalCommands((key, enrolled[key]) for key in shared if key in enrolled),
    }
    methods = dict.fromkeys((VARIANTS[0], chosen))
    results = {name: {method.name: {} for method in methods} for name in models}
    for speaker, prompts in tests.items():
        queries = features(visual, root, "TaL80", speaker, prompts, download=download)
        unknown = [key for key in prompts if key not in shared]
        for name, model in models.items():
            for method in methods:
                threshold = development[method.name]["maximum_distance"]
                observed = records(model, queries, shared, method)
                negatives = records(model, queries, unknown, method)
                results[name][method.name][speaker] = {
                    **counts(observed, threshold),
                    "unregistered_takes": len(negatives),
                    "unregistered_accepted": sum(score is not None and score <= threshold for _, score in negatives),
                    "unusable_takes": len(prompts) - len(queries),
                }
    return {
        name: {
            "usable_enrollment_labels": len(models[name].labels),
            "scored_registered_labels": len(shared),
            "results": {method: {
                "total": {field: sum(row[field] for row in speakers.values())
                          for field in next(iter(speakers.values()))},
                "by_speaker": speakers,
            } for method, speakers in variants.items()},
        } for name, variants in results.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=Path("runs/silent-camera"), type=Path)
    parser.add_argument("--runtime", default=Path("runs/visual"), type=Path)
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    visual = VisualReader(args.runtime, beam=1, encoder_device=args.encoder_device)
    import torch
    torch.set_num_threads(1)
    visual.cv.setNumThreads(1)
    model, queries, positives, negatives = dev_split(visual, args.data_dir, download=args.download)
    chosen, development = select_variant(model, queries, positives, negatives)
    result = {
        "sensor": "video only",
        "mode": "physically silent enrollment and physically silent query",
        "encoder": {"model": "Auto-AVSR LRS3_V_WER19.1", "device": args.encoder_device},
        "source": "https://ultrasuite.github.io/data/tal_corpus/",
        "input": "TaL 320×240 lower-face videos with supplied boundaries and fixed ROI. No live face tracking.",
        "development": {"dataset": "TaL1", "enrollment_day": DAYS[0], "query_day": DAYS[1],
                        "participants": 1, "usable_enrollment_labels": len(model.labels),
                        "selected_variant": chosen.name, "variants": development},
        "selection": "Maximize development clean top-1, then total correct across two local-tempo perturbations of embeddings, then candidate order.",
        "gate_calibration": "Each method has one distance threshold selected once on TaL1 to balance correct registered acceptance and unrelated rejection.",
    }
    print(f"Development selected {chosen.name}", file=sys.stderr, flush=True)
    if not args.development_only:
        result["holdout"] = {
            "dataset": "TaL80", "enrollment_speakers": list(SPEAKERS[:2]),
            "query_speakers": list(SPEAKERS[2:]),
            "evaluated_registered_labels": 8,
            "scope": "Eight shared labels are evaluated. The 20-label enrollment adds 12 distractors without held-out examples.",
            "panels": cross_speaker(visual, args.data_dir, chosen, development, download=args.download),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
