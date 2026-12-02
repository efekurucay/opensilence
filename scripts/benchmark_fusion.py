"""Compare camera, ultrasound echo and fusion on matched SoniSpeech prompts."""

import json
import wave
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from opensilence.fusion import evaluate_fusion
from opensilence.fusion_capture import aligner, camera_features
from opensilence.protocol import Header, Recording
from opensilence.visual import file_frames
from scripts.benchmark_visual import DatasetArchive

BASE = "https://ecommons.cornell.edu/server/api/core/bitstreams/"
ARCHIVES = {
    "silent_eval": ("e90a3bf5-9f23-496d-8ab5-38badebf1392", 8550497550),
    "voiced_eval": ("c69ba806-d68d-469c-bec7-fdd394ca218f", 8550503098),
    "reference": ("9b5499c0-a6a3-45a4-b430-336651db7f84", 8558571310),
}
RATE = 100_000
PERIOD = 500
RUNTIME = Path("runs/visual")
ROOT = Path("runs/fusion/sonispeech")


def download(key, names):
    missing = [(name, target) for name, target in names if not target.is_file()]
    if not missing:
        return
    asset, size = ARCHIVES[key]
    with ZipFile(DatasetArchive(f"{BASE}{asset}/content", size)) as archive:
        for name, target in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))


def data_for(mode):
    folder = ROOT / mode / "session_001"
    download(mode, [(f"SoniSpeech_{mode}/session_001/{n}", folder / n)
                    for n in ("audio.wav", "video.mp4", "transcript.json")])
    return folder


def wav_samples(path, start=0, duration=None):
    with wave.open(str(path), "rb") as audio:
        if audio.getframerate() != RATE or audio.getsampwidth() != 2:
            raise ValueError("expected the SoniSpeech 100 kHz PCM recording")
        audio.setpos(round(start * RATE))
        raw = audio.readframes(audio.getnframes() if duration is None else round(duration * RATE))
        return np.frombuffer(raw, dtype="<i2").reshape(-1, audio.getnchannels())


def sonar_features(audio, references):
    blocks = audio[:len(audio) // PERIOD * PERIOD].reshape(-1, PERIOD, 2)
    measured = np.fft.rfft(blocks, axis=1)
    frequencies = np.fft.rfftfreq(PERIOD, 1 / RATE)
    magnitudes = []
    for reference, lower in zip(references, (18_000, 29_000), strict=True):
        mask = (frequencies >= lower) & (frequencies < lower + 10_000)
        matched = np.fft.irfft(measured * reference.conj()[None, :, None]
                              * mask[None, :, None], n=PERIOD, axis=1)
        echo = np.abs(matched)
        strongest = np.mean(echo[:40], axis=(0, 2)).argmax()
        bins = (strongest + np.arange(-20, 96, 4)) % PERIOD
        magnitudes.append(echo[:, bins].reshape(len(blocks), -1))
    return np.concatenate(magnitudes, axis=1).astype(np.float32)


def record(source, mode, label, articulation, times, values):
    names = [f"feature-{i}" for i in range(values.shape[1])]
    header = Header(source, "features", names, [], "participant", mode, label, "dataset",
                    articulation=articulation)
    return Recording(header, (np.asarray(times) * 1e9).round().astype(np.int64), values)


def split(cv, folder, prompts, mode, references, labels):
    pairs = []
    for label in labels:
        item = prompts[label]
        start, duration = item["start"], item["end"] - item["start"]
        t, visual = camera_features(file_frames(cv, folder / "video.mp4", start, duration), RUNTIME)
        sensor = sonar_features(wav_samples(folder / "audio.wav", start, duration), references)
        articulation = "silent" if mode == "silent_eval" else "vocalized"
        pairs.append((
            record("sonispeech-camera", mode, label, articulation, t, visual),
            record("sonispeech-ultrasound", mode, label, articulation,
                   np.arange(len(sensor)) / 200, sensor),
        ))
    return pairs


def main():
    train, test = (data_for(mode) for mode in ("voiced_eval", "silent_eval"))
    train_prompts, test_prompts = (json.loads((p / "transcript.json").read_text())
                                   for p in (train, test))
    labels = sorted(test_prompts)[:20]
    if len(labels) != 20 or any(train_prompts[k]["transcript"] != test_prompts[k]["transcript"]
                               for k in labels):
        raise ValueError("voiced and silent prompts do not match")
    names = [f"echo_profiles/tx_signals/fmcw{hz}_b10000_l500_100k.wav"
             for hz in (18000, 29000)]
    download("reference", [(name, ROOT / name) for name in names])
    references = [np.fft.rfft(wav_samples(ROOT / name).ravel()) for name in names]
    cv, _, _ = aligner(RUNTIME)
    report = evaluate_fusion(split(cv, train, train_prompts, "voiced_eval", references, labels),
                             split(cv, test, test_prompts, "silent_eval", references, labels),
                             "session")
    report.update(dataset="SoniSpeech", scope="closed-set matched utterance retrieval",
                  training="voiced_eval/session_001", testing="silent_eval/session_001",
                  classes=len(labels), majority_baseline=1 / len(labels))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
