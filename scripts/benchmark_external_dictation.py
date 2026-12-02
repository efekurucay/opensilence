"""Evaluate camera dictation on external opt-in silent mouth crops."""

import argparse
import io
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

import numpy as np

from opensilence.recognition import word_errors
from opensilence.visual import VisualReader
from scripts.benchmark_visual import normalize

DATASET = "eschmechel/heard-lipread-pairs"
REVISION = "765c9c4a8831c32a9e0f099a587bd2705f616cc4"
CACHE = Path("runs/heard-external")


def download(url, max_bytes):
    with urlopen(url, timeout=30) as response:
        content = response.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError("dataset file exceeded its expected size")
    return content


def pair_file(name, max_bytes):
    target = CACHE / PurePosixPath(name).name
    if not target.is_file():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
        target.write_bytes(download(url, max_bytes))
    return target.read_bytes()


def clips(reader):
    index = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/pairs"
    files = json.loads(download(index, 1_000_000))
    for entry in sorted(files, key=lambda item: item["path"]):
        path = PurePosixPath(entry["path"])
        if path.parent != PurePosixPath("pairs") or path.suffix != ".npz":
            continue
        with np.load(io.BytesIO(pair_file(str(path), 8 * 1024 * 1024)), allow_pickle=False) as data:
            crops = data["crops"]
        metadata = json.loads(pair_file(str(path.with_suffix(".json")), 32_768))
        if crops.shape[1:] != (96, 96) or crops.dtype != np.uint8:
            raise ValueError("unexpected mouth crop format")
        yield path.stem, metadata["source"], normalize(metadata["text"]), reader.encode(crops), len(crops)


def evaluate(reader, recordings):
    rows = []
    for clip_id, source, expected, features, frames in recordings:
        predicted = normalize(reader.beam_search(features))
        edits, words = word_errors(expected, predicted)
        rows.append({"id": clip_id, "source": source, "frames": frames, "errors": edits, "words": words,
                     "exact": edits == 0})
    return rows


def aggregate(rows):
    errors = sum(row["errors"] for row in rows)
    words = sum(row["words"] for row in rows)
    return {"clips": len(rows), "errors": errors, "words": words, "wer": errors / words if words else None,
            "exact": sum(row["exact"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--ctc-head", type=Path)
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    visual = VisualReader(args.runtime, beam=12, encoder_device=args.encoder_device)
    recordings = list(clips(visual.reader))
    if not recordings:
        raise ValueError("external benchmark supplied no clips")
    standard = evaluate(visual.reader, recordings)
    models = [("standard", standard)]
    if args.ctc_head is not None:
        visual.load_ctc_head(args.ctc_head)
        models.append(("adapted", evaluate(visual.reader, recordings)))
    reports = [{"model": name, "all": aggregate(rows),
                "typed_references": aggregate([row for row in rows if row["source"] == "typed"]),
                "rows": rows} for name, rows in models]
    print(json.dumps({"dataset": DATASET, "revision": REVISION, "input": "prepared mouth crops",
                      "results": reports}, indent=2))


if __name__ == "__main__":
    main()
