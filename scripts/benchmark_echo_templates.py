"""Compare fixed ultrasound template features on SoniSpeech eyewear recordings."""

import argparse
import json
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter1d

from opensilence.personal import PersonalCommands, trajectory
from scripts.benchmark_commands import SESSIONS, load
from scripts.benchmark_fusion import BASE, ROOT, download, sonar_features, wav_samples
from scripts.benchmark_visual import DatasetArchive


def recordings(session, mode, prompts, labels, references):
    audio = ROOT / mode / f"session_{session}" / "audio.wav"
    if not audio.is_file():
        audio.parent.mkdir(parents=True, exist_ok=True)
        asset, size = SESSIONS[session][mode]
        with ZipFile(DatasetArchive(f"{BASE}{asset}/content", size)) as archive:
            audio.write_bytes(archive.read(f"SoniSpeech_{mode}/session_{session}/audio.wav"))
    result = {}
    for label in labels:
        clip = prompts[label]
        samples = wav_samples(audio, clip["start"], clip["end"] - clip["start"])
        result[label] = sonar_features(samples, references)
    return result


def transform(values, kind):
    if kind == "raw":
        return values
    smooth = gaussian_filter1d(values, 4, axis=0)
    if kind == "centered":
        return smooth - np.median(smooth, axis=0)
    difference = np.diff(smooth, axis=0)
    if kind == "delta":
        return difference
    return gaussian_filter1d(np.abs(difference), 8, axis=0)


def evaluate(session):
    names = [f"echo_profiles/tx_signals/fmcw{hz}_b10000_l500_100k.wav" for hz in (18000, 29000)]
    download("reference", [(name, ROOT / name) for name in names])
    references = [np.fft.rfft(wav_samples(ROOT / name).ravel()) for name in names]
    _, prompts = load(session, "silent_eval", include_video=False)
    labels = sorted(prompts)[:20]
    _, enrolled = load(session, "voiced_eval", include_video=False)
    if len(labels) != 20 or any(enrolled[label]["transcript"] != prompts[label]["transcript"]
                               for label in labels):
        raise ValueError("voiced and silent prompts do not match")
    train = recordings(session, "voiced_eval", enrolled, labels, references)
    test = recordings(session, "silent_eval", prompts, labels, references)
    counts = {}
    for kind in ("raw", "centered", "delta", "delta-amplitude"):
        transformed = {label: transform(values, kind) for label, values in train.items()}
        deviations = np.concatenate(list(transformed.values())).std(axis=0)
        scale = np.maximum(deviations, max(float(deviations.max()) * 0.01, 1e-8))
        model = PersonalCommands([(label, trajectory(values / scale))
                                  for label, values in transformed.items()])
        counts[kind] = sum(model.predict(trajectory(transform(values, kind) / scale))["text"] == label
                           for label, values in test.items())
    return {"dataset": "SoniSpeech", "session": session, "commands": len(labels),
            "input": "100 kHz ultrasound from instrumented eyewear", "random_correct": 1,
            "voiced_examples_per_phrase": 1, "match_counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", choices=("001", "009"), required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.session), indent=2))


if __name__ == "__main__":
    main()
