"""Replay the dictation review gate on silent speech and labelled controls."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.parse import quote, urlencode
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from opensilence.macos_worker import DICTATION_APERTURE_THRESHOLD, DICTATION_REVIEW_TRAVEL_THRESHOLD
from opensilence.visual import InsufficientVideo, VisualReader, file_frames
from scripts.benchmark_capture_quality import observe
from scripts.benchmark_commands import ASSET_06, load
from scripts.benchmark_visual_adaptation import fetch_session

MIRROR = "enider/yawdd-dataset"
API = "https://www.kaggle.com/api/v1/datasets"
CONTROLS = ("Normal", "Yawning")
SESSIONS = ("001", "006", "009", "013", "016", "018")


def inventory(directory):
    cache = directory / "candidates.json"
    if cache.exists():
        return json.loads(cache.read_text())
    token = None
    files = []
    while True:
        query = {"pageSize": 100}
        if token:
            query["pageToken"] = token
        with urlopen(f"{API}/list/{MIRROR}?{urlencode(query)}", timeout=30) as response:
            page = json.load(response)
        files.extend(page["datasetFiles"])
        token = page.get("nextPageToken")
        if not token:
            break
    cache.write_text(json.dumps(files))
    return files


def panel(files):
    candidates = {"Female": {}, "Male": {}}
    pattern = re.compile(r"(\d+)-(Female|Male).*-(Normal|Yawning)\.avi$", re.I)
    for entry in files:
        remote = entry["name"]
        match = pattern.match(PurePosixPath(remote).name)
        if remote.startswith("Mirror/") and match:
            number, group, label = match.groups()
            entries = candidates[group.capitalize()].setdefault(int(number), {})
            entries[label.capitalize()] = remote
    result = {}
    for group, items in candidates.items():
        paired = [(number, paths) for number, paths in sorted(items.items()) if set(paths) == set(CONTROLS)]
        for number, paths in paired[16:]:
            result[f"{group}-{number}"] = paths
    return [(subject, label, remote) for subject in sorted(result)[:32]
            for label, remote in sorted(result[subject].items())]


def download(directory, fixture):
    participant, label, remote = fixture
    path = directory / f"{participant}-{label}.avi"
    if path.exists():
        return path
    with urlopen(f"{API}/download/{MIRROR}/{quote(remote, safe='')}", timeout=60) as response:
        data = response.read(25_000_001)
    if len(data) > 25_000_000:
        raise ValueError("Control recording exceeded its archive size limit")
    with ZipFile(BytesIO(data)) as archive:
        member, = [item for item in archive.infolist()
                   if item.filename.lower().endswith(".avi") and item.file_size < 60_000_000]
        path.write_bytes(archive.read(member))
    return path


def recording_length(cv, path):
    capture = cv.VideoCapture(str(path))
    try:
        fps = capture.get(cv.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError(f"Cannot read {path}")
        return capture.get(cv.CAP_PROP_FRAME_COUNT) / fps
    finally:
        capture.release()


def strongest_opening(visual, path, length):
    with visual.take() as take:
        for index, (elapsed, frame) in enumerate(file_frames(visual.cv, path, 0, length)):
            if index % 3 == 0:
                take.add(elapsed, frame)
        openings = take.aperture_samples(None)
        if not openings:
            return length / 2
        trend = np.convolve(np.pad(openings, (2, 2), mode="edge"), [1, 2, 3, 2, 1], mode="valid")
        return take._mouth_opening_times[int(np.argmax(trend))]


def measure(visual, frames, label, report):
    for condition, step in (("source_rate", 1), ("half_rate", 2)):
        counts = report[condition].setdefault(label, Counter(takes=0, usable=0, stock_eligible=0,
                                                             eligible_with_motion_review=0))
        counts["takes"] += 1
        with visual.take() as take:
            ready_at = observe(take, frames[::step])
            try:
                take.prepare(ready_at=ready_at)
            except InsufficientVideo as error:
                counts[error.hint] += 1
                continue
            counts["usable"] += 1
            if take.lip_aperture_span(ready_at=ready_at) >= DICTATION_APERTURE_THRESHOLD:
                counts["stock_eligible"] += 1
                counts["eligible_with_motion_review"] += (
                    take.lip_motion_travel(ready_at=ready_at) >= DICTATION_REVIEW_TRAVEL_THRESHOLD)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("runs/yawdd-review"))
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    args = parser.parse_args()
    directory = args.data_dir
    directory.mkdir(parents=True, exist_ok=True)
    controls = panel(inventory(directory))
    if len(controls) != 64:
        raise ValueError("Expected two control recordings for each of 32 different people")
    with ThreadPoolExecutor(max_workers=4) as workers:
        fixtures = list(workers.map(lambda item: download(directory, item), controls))

    visual = VisualReader(args.runtime, beam=1)
    report = {"source_rate": {}, "half_rate": {}}
    for session in SESSIONS:
        if session in ("006", "018"):
            folder, text = fetch_session(args.runtime / "samples",
                                         f"SoniSpeech_silent_eval/session_{session}", ASSET_06)
        else:
            folder, text = load(session, "silent_eval")
        clips = sorted(text.values(), key=lambda row: row["start"])
        if session not in ("006", "018"):
            clips = clips[20:]
        for row in clips:
            length = row["end"] - row["start"]
            label = "silent_at_most_2_5s" if length <= 2.5 else "silent_above_2_5s"
            frames = list(file_frames(visual.cv, folder / "video.mp4", row["start"], length))
            measure(visual, frames, label, report)
        print(f"SoniSpeech {session}: {len(clips)} clips", file=sys.stderr, flush=True)
    for (_, label, _), path in zip(controls, fixtures, strict=True):
        length = recording_length(visual.cv, path)
        center = strongest_opening(visual, path, length) if label == "Yawning" else length / 2
        start = max(0, min(center - 1.7, length - 3.4))
        frames = list(file_frames(visual.cv, path, start, min(3.4, length)))
        measure(visual, frames, label, report)

    print(json.dumps({
        "positive_dataset": "SoniSpeech", "positive_source": "https://doi.org/10.7298/xjjr-9m85",
        "positive_participants": 1,
        "control_dataset": "YawDD", "control_source": "https://doi.org/10.21227/e1qm-hb90",
        "control_participants": 32,
        "scope": "Camera capture and review flag only. No text decoding or automatic insertion.",
        "threshold": DICTATION_REVIEW_TRAVEL_THRESHOLD,
        "results": report,
    }, indent=2))


if __name__ == "__main__":
    main()
