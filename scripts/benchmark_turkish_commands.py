"""Test camera command templates on held-out clips of vocalized Turkish."""

import json
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from subprocess import check_output
from time import time_ns
from zipfile import ZipFile

import numpy as np

from opensilence.personal import PersonalCommands, extract
from opensilence.visual import InsufficientVideo, VisualReader
from scripts.benchmark_commands import RUNTIME
from scripts.benchmark_visual import DatasetArchive

BASE = "https://data.mendeley.com/public-api/datasets/4t8vs4dr4v"
CACHE = Path("runs/turkish-commands-eligible")
CLIPS_PER_SPLIT = 3


def curl(*args):
    return check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "30", *args])


class ClipArchive(DatasetArchive):
    buffer = b""
    begin = 0

    def prefetch(self, start, end):
        if not 0 < end - start < 60_000_000:
            raise ValueError("unexpected sparse clip in ZIP")
        self.seek(start)
        self.buffer = super().read(end - start)
        self.begin = start

    def read(self, count=-1):
        if (count >= 0 and self.begin <= self.position
                and self.position + count <= self.begin + len(self.buffer)):
            start = self.position - self.begin
            self.position += count
            return self.buffer[start:start + count]
        return super().read(count)


def process(reader, archive_file):
    label = Path(archive_file["filename"]).stem
    cache = CACHE / f"{label}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}
    location = archive_file["content_details"]
    url = curl("--range", "0-63", "-o", "/dev/null", "-w", "%{url_effective}",
               f"{location['download_url']}?check={time_ns()}").decode()
    source = ClipArchive(url, location["size"])
    result = {}
    with ZipFile(source) as archive:
        members = defaultdict(list)
        order = sorted(archive.infolist(), key=lambda item: item.header_offset)
        end_offsets = {item.header_offset: end for item, end in zip(
            order, [*(item.header_offset for item in order[1:]), archive.start_dir], strict=True
        )}
        for item in order:
            name = PurePosixPath(item.filename)
            if name.suffix.lower() == ".jpg" and name.stem.isdecimal() and name.parent.name.isdecimal():
                members[name.parent.name].append(item)
        groups = sorted(members)
        half = len(groups) // 2
        for phase, half_groups in (("train", groups[:half]), ("test", groups[half:])):
            eligible = [name for name in half_groups if len(members[name]) >= 12]
            indices = np.linspace(0, len(eligible) - 1, num=min(CLIPS_PER_SPLIT, len(eligible)), dtype=int)
            for index in indices:
                group = eligible[index]
                parts = sorted(members[group], key=lambda item: int(PurePosixPath(item.filename).stem))
                start = min(item.header_offset for item in parts)
                stop = max(end_offsets[item.header_offset] for item in parts)
                source.prefetch(start, stop)

                def frames():
                    for i, item in enumerate(parts):
                        frame = reader.cv.imdecode(np.frombuffer(archive.read(item), dtype=np.uint8),
                                                   reader.cv.IMREAD_COLOR)
                        if frame is not None:
                            yield i / 30, frame

                try:
                    result[f"{phase}-{group}"], _ = extract(reader, frames())
                except InsufficientVideo:
                    pass
        np.savez_compressed(cache, **result)
    return result


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    dirs = json.loads(curl(f"{BASE}/folders/1"))
    folder = next(d["id"] for d in dirs if d["name"] == "FULL_Visual_Lip_Reading_Dataset")
    files = json.loads(curl(f"{BASE}/files?folder_id={folder}&version=1&$start=0&$limit=1000"))
    reader = VisualReader(RUNTIME, beam=1)
    training, test, counts = [], [], {}
    for entry in sorted(files, key=lambda f: f["filename"]):
        label = Path(entry["filename"]).stem
        examples = process(reader, entry)
        train_count = sum(key.startswith("train") for key in examples)
        test_count = len(examples) - train_count
        counts[label] = {"enrolled": train_count, "test_features": test_count, "correct": 0}
        print(f"{label}: {train_count} enrollment, {test_count} test feature sets",
              file=sys.stderr, flush=True)
        for key, features in examples.items():
            (training if key.startswith("train") else test).append((label, features))
    model = PersonalCommands(training)
    for label, sample in test:
        counts[label]["correct"] += model.predict(sample)["text"] == label
    print(json.dumps({
        "dataset": "Visual Lip Reading Dataset in Turkish",
        "dataset_doi": "10.17632/4t8vs4dr4v.1",
        "articulation": "vocalized",
        "split": "disjoint clip-ID halves per class, at least 12 archived frames",
        "registered_classes": len(model.labels),
        "requested_classes": len(files),
        "training_extracted": len(training),
        "test_extracted": len(test),
        "test_requested": CLIPS_PER_SPLIT * len(files),
        "correct": sum(row["correct"] for row in counts.values()),
        "per_class": counts,
    }, indent=2))


if __name__ == "__main__":
    main()
