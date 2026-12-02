"""Features, a nearest-centroid command baseline, and transcript scoring."""

from collections import Counter
import unicodedata

import numpy as np

from .protocol import read_recording, sweep_magnitude_db


def load_split(root):
    paths = sorted(root.rglob("*.jsonl"))
    if not paths:
        raise ValueError(f"{root}: no recordings")
    recordings = [read_recording(path) for path in paths]
    require_layout(recordings)
    return recordings


def require_layout(recordings):
    layout = recordings[0].header.layout
    if any(recording.header.layout != layout for recording in recordings):
        raise ValueError("recordings must use the same source, frame kind and channel layout")


def group(recording, split_by):
    header = recording.header
    if split_by == "speaker":
        return header.speaker
    return header.speaker, header.session


def validate_split(train, test, split_by):
    require_layout([*train, *test])
    overlap = {group(recording, split_by) for recording in train} & {
        group(recording, split_by) for recording in test
    }
    if overlap:
        raise ValueError(f"{split_by} leakage between train and test: {sorted(overlap)}")


def frame_features(recording):
    values = (sweep_magnitude_db(recording.values) if recording.header.kind == "sweep-iq"
              else recording.values.astype(np.float64))
    return values - np.median(values, axis=0)


def command_features(recording, steps=32):
    values = frame_features(recording)
    elapsed = (recording.timestamps_ns - recording.timestamps_ns[0]).astype(np.float64)
    grid = np.linspace(0, elapsed[-1], steps)
    return np.stack([np.interp(grid, elapsed, channel) for channel in values.T], axis=1)


def evaluate_commands(train, test, split_by):
    if split_by is not None:
        validate_split(train, test, split_by)
    else:
        require_layout([*train, *test])
    labels = sorted({recording.header.prompt for recording in train})
    if len(labels) < 2:
        raise ValueError("command classification needs at least two training labels")
    unseen = {recording.header.prompt for recording in test} - set(labels)
    if unseen:
        raise ValueError(f"unseen test labels in closed-vocabulary evaluation: {sorted(unseen)}")
    training = np.stack([command_features(recording) for recording in train])
    deviations = training.std(axis=(0, 1))
    floors = max(float(deviations.max()) * 0.01, 1e-8)
    scale = np.maximum(deviations, floors)
    train_labels = np.array([recording.header.prompt for recording in train])
    templates = np.stack([training[train_labels == label].mean(axis=0) for label in labels])
    counts = Counter()
    correct_by_speaker = Counter()
    total_by_speaker = Counter()
    for recording in test:
        features = command_features(recording)
        distances = np.mean(((templates - features) / scale) ** 2, axis=(1, 2))
        prediction = labels[int(np.argmin(distances))]
        expected = recording.header.prompt
        speaker = recording.header.speaker
        counts[expected, prediction] += 1
        total_by_speaker[speaker] += 1
        correct_by_speaker[speaker] += prediction == expected
    correct = sum(counts[label, label] for label in labels)
    training_counts = Counter(train_labels.tolist())
    majority = min(labels, key=lambda label: (-training_counts[label], label))
    test_counts = Counter(recording.header.prompt for recording in test)
    return {
        "baseline": "resampled-nearest-centroid",
        "source": train[0].header.source,
        "split_by": split_by or "within-session repetition",
        "train": len(train),
        "test": len(test),
        "classes": len(labels),
        "accuracy": correct / len(test),
        "majority_accuracy": test_counts[majority] / len(test),
        "per_speaker": {
            speaker: {"correct": correct_by_speaker[speaker], "total": total}
            for speaker, total in sorted(total_by_speaker.items())
        },
        "confusion": [
            {"expected": actual, "predicted": predicted, "count": count}
            for (actual, predicted), count in sorted(counts.items())
        ],
    }


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def word_errors(reference, prediction):
    reference = normalize_text(reference).split()
    prediction = normalize_text(prediction).split()
    distances = list(range(len(prediction) + 1))
    for index, actual in enumerate(reference, 1):
        row = [index]
        for column, predicted in enumerate(prediction, 1):
            row.append(min(row[-1] + 1, distances[column] + 1,
                           distances[column - 1] + (actual != predicted)))
        distances = row
    return distances[-1], len(reference)
