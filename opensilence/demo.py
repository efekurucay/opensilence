"""Deterministic synthetic fixtures for exercising the complete pipeline."""

import numpy as np

from .protocol import Header, write_recording


def generate_demo(root):
    rng = np.random.default_rng(42)
    frequencies = list(range(500_000_000, 600_000_001, 20_000_000))
    prompts = ("open", "close", "pause", "resume")
    for split, speakers in (("train", ("a", "b", "c")), ("test", ("d", "e"))):
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        for speaker in speakers:
            for index, prompt in enumerate(prompts):
                for trial in range(3):
                    length = int(rng.integers(36, 56))
                    times = np.arange(length) / (length - 1)
                    envelope = np.sin(np.pi * times) ** 2
                    pattern = np.sin((index + 2) * np.pi * times)
                    centered = envelope[:, None] * pattern[:, None]
                    tones = np.linspace(0.1, 0.23, len(frequencies))
                    real = tones + 0.04 * centered
                    imag = (0.005 + 0.008 * centered) * np.ones_like(tones)
                    values = np.stack([real, imag], axis=-1).reshape(length, -1)
                    values += rng.normal(0, 0.0008, values.shape)
                    header = Header(
                        "synthetic", "sweep-iq", ["S21"], frequencies, speaker,
                        "session-a", prompt, "synthetic", 50, "synthetic",
                    )
                    write_recording(
                        folder / f"{speaker}-{prompt}-{trial}.jsonl", header,
                        ((row * 20_000_000, value) for row, value in enumerate(values)),
                    )


def generate_ctc_demo(root):
    rng = np.random.default_rng(42)
    alphabet = " abdemnoprstu"
    features = [f"sensor-{index}" for index in range(len(alphabet))]
    for split, speakers, prompts in (
        ("train", "abc", ("open door", "pause menu", "resume step", "stop")),
        ("test", "de", ("open menu", "pause step", "resume", "stop door")),
    ):
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        for speaker in speakers:
            offset = rng.normal(0, 0.08, len(features))
            for index, prompt in enumerate(prompts):
                for trial in range(5):
                    sequence = [np.zeros(len(features))]
                    for character in prompt:
                        peak = np.zeros(len(features))
                        peak[alphabet.index(character)] = 1
                        sequence.extend([peak] * int(rng.integers(2, 5)))
                        sequence.append(np.zeros(len(features)))
                    sequence.extend(np.zeros((8, len(features))))
                    values = np.array(sequence) + offset
                    values += rng.normal(0, 0.03, values.shape)
                    header = Header("synthetic-ctc", "features", features, [], speaker,
                                    "session-a", prompt, "synthetic", 50, "synthetic")
                    write_recording(
                        folder / f"{speaker}-{index}-{trial}.jsonl", header,
                        ((row * 20_000_000, value) for row, value in enumerate(values)),
                    )
