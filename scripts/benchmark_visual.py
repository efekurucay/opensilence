"""Fetch and score the first 20 true-silent SoniSpeech examples in a session."""

import argparse
import io
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from opensilence.recognition import word_errors
from opensilence.visual import InsufficientVideo, VisualReader, file_frames

ASSET = (
    "https://ecommons.cornell.edu/server/api/core/bitstreams/"
    "e90a3bf5-9f23-496d-8ab5-38badebf1392/content"
)
ARCHIVE_SIZE = 8550497550


class DatasetArchive(io.RawIOBase):
    """Read only the selected ZIP members through byte ranges."""

    def __init__(self, url=ASSET, size=ARCHIVE_SIZE):
        self.url = url
        self.size = size
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, count=-1):
        start = self.position
        end = min(self.size, start + count) if count >= 0 else self.size
        if end <= start:
            return b""
        request = Request(self.url, headers={
            "Range": f"bytes={start}-{end - 1}", "User-Agent": "OpenSilence research",
        })
        with urlopen(request, timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != (
                f"bytes {start}-{end - 1}/{self.size}"
            ):
                raise OSError("the archive server did not honor the requested byte range")
            data = response.read(end - start)
        if len(data) != end - start:
            raise OSError("the archive server returned an incomplete byte range")
        self.position = end
        return data


def fetch(folder, session):
    folder.mkdir(parents=True, exist_ok=True)
    names = ("transcript.json", "video.mp4")
    missing = [name for name in names if not (folder / name).exists()]
    if missing:
        with ZipFile(DatasetArchive()) as archive:
            for name in missing:
                data = archive.read(f"{session}/{name}")
                (folder / name).write_bytes(data)


def normalize(text):
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'"))


def evaluate(folder, runtime, session):
    reference = json.loads((folder / "transcript.json").read_text())
    reader = VisualReader(runtime, beam=12)
    rows = []
    for segment, prompt in sorted(reference.items())[:20]:
        expected = normalize(prompt["transcript"])
        try:
            result = reader.read(file_frames(
                reader.cv, folder / "video.mp4", prompt["start"], prompt["end"] - prompt["start"],
            ))
            predicted = normalize(result["text"])
            abstained = not predicted.strip()
        except InsufficientVideo:
            predicted = ""
            abstained = True
        edits, words = word_errors(expected, predicted)
        rows.append({"id": segment, "word_edits": edits, "reference_words": words,
                     "abstained": abstained, "exact": edits == 0})
    errors = sum(row["word_edits"] for row in rows)
    words = sum(row["reference_words"] for row in rows)
    return {
        "dataset": "SoniSpeech", "session": session, "articulation": "silent",
        "model": "Auto-AVSR LRS3_V_WER19.1", "input": "video-only",
        "segments": len(rows), "word_edits": errors, "reference_words": words,
        "wer": errors / words, "exact_segments": sum(row["exact"] for row in rows),
        "abstentions": sum(row["abstained"] for row in rows), "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--session", choices=("001", "009"), default="001")
    args = parser.parse_args()
    session = f"SoniSpeech_silent_eval/session_{args.session}"
    folder = args.runtime / "samples" / session
    fetch(folder, session)
    print(json.dumps(evaluate(folder, args.runtime, session), indent=2))


if __name__ == "__main__":
    main()
