"""Compare batch and post-capture command latency on two silent SoniSpeech clips."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter

from opensilence.personal import CommandReader, PersonalCommands, extract
from opensilence.visual import VisualReader, file_frames
from scripts.benchmark_commands import RUNTIME, load


def evaluate(devices):
    voiced, enrollment = load("009", "voiced_eval")
    silent, prompts = load("009", "silent_eval")
    labels = sorted(prompts)[:2]

    def frames(reader, folder, prompt):
        return file_frames(reader.cv, folder / "video.mp4", prompt["start"],
                           prompt["end"] - prompt["start"])

    enrollment_reader = VisualReader(RUNTIME, beam=1)
    model = PersonalCommands([
        (label, extract(enrollment_reader, frames(enrollment_reader, voiced, enrollment[label]))[0])
        for label in labels
    ])
    del enrollment_reader
    results = {}
    for device in devices:
        visual = VisualReader(RUNTIME, beam=1, encoder_device=device)
        reader = CommandReader(visual, model.predict, learning=False)
        reader.read(frames(reader, silent, prompts[labels[0]]))
        rows = []
        for _ in range(3):
            for label in labels:
                batch = reader.read(frames(reader, silent, prompts[label]))
                with visual.take() as take:
                    started = perf_counter()
                    for timestamp, frame in frames(reader, silent, prompts[label]):
                        take.add(timestamp, frame)
                    acquired = perf_counter() - started
                    captured = reader.finish(take)
                if batch["text"] != label or captured["text"] != label:
                    raise ValueError(f"incorrect command prediction for {label}")
                rows.append({"id": label, "frames": batch["frames"],
                             "batch_seconds": batch["processing_seconds"],
                             "post_capture_seconds": captured["processing_seconds"],
                             "decode_and_track_seconds": round(acquired, 3)})
        results[device] = {"runs": rows,
                           "median_batch_seconds": median(row["batch_seconds"] for row in rows),
                           "median_post_capture_seconds": median(row["post_capture_seconds"] for row in rows)}
    return {"dataset": "SoniSpeech", "session": "009", "machine": platform.machine(),
            "platform": platform.platform(), "scope": "video-file simulation of camera acquisition",
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), action="append", dest="devices")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.devices or ["cpu", "mps"]), indent=2))


if __name__ == "__main__":
    main()
