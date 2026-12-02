"""Local video-only dictation using a separately installed visual checkpoint."""

import argparse
from bisect import bisect_left
from contextlib import ExitStack
import json
import math
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np


class InsufficientVideo(ValueError):
    """A take is too short or its face cannot be tracked."""

    def __init__(self, message, *, hint=None):
        super().__init__(message)
        self.hint = hint


class VisualTake:
    def __init__(self, visual):
        self.visual = visual
        self.detector = visual.tracker()
        self.center_detector = None
        self.tracking_center = False
        self.tracking_misses = 0
        self.timestamps, self.grays, self.anchors = [], [], []
        self._mouth_openings = []
        self._mouth_opening_times = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.detector.close()
        if self.center_detector is not None:
            self.center_detector.close()

    def add(self, elapsed, frame):
        timestamp_ms = round(elapsed * 1000)
        if self.timestamps and timestamp_ms <= round(self.timestamps[-1] * 1000):
            return
        frame = self.visual.resize(frame)
        detected = self.track_face(frame, timestamp_ms)
        self.timestamps.append(elapsed)
        self.grays.append(self.visual.cv.cvtColor(frame, self.visual.cv.COLOR_BGR2GRAY))
        self.anchors.append(detected[0] if detected is not None else None)
        if detected is not None:
            opening = detected[1]
            if math.isfinite(opening):
                self._mouth_openings.append(opening)
                self._mouth_opening_times.append(elapsed)

    def track_face(self, frame, timestamp_ms):
        detected = self.detect_face(frame, timestamp_ms, self.tracking_center)
        if detected is not None:
            self.tracking_misses = 0
            return detected
        self.tracking_misses += 1
        if self.tracking_misses < 3:
            return None
        self.tracking_misses = 0
        alternate = not self.tracking_center
        detected = self.detect_face(frame, timestamp_ms, alternate)
        if detected is not None:
            self.tracking_center = alternate
        return detected

    def detect_face(self, frame, timestamp_ms, center):
        if not center:
            detected = self.detector.detect(frame, timestamp_ms)
            return None if detected is None else (detected.anchors, detected.mouth_open)
        if self.center_detector is None:
            self.center_detector = self.visual.tracker()
        height, width = frame.shape[:2]
        x, y = round(width * 0.175), round(height * 0.175)
        region = frame[y:height - y, x:width - x]
        zoom = self.visual.cv.resize(region, (width, height), interpolation=self.visual.cv.INTER_LINEAR)
        detected = self.center_detector.detect(zoom, timestamp_ms)
        if detected is None:
            return None
        # The crop helps the tracker find a small face. Align the mouth on the original pixels.
        scale = np.array([region.shape[1] / width, region.shape[0] / height], dtype=np.float32)
        return detected.anchors * scale + np.array([x, y], dtype=np.float32), detected.mouth_open

    @staticmethod
    def capture_boundary(ready_at):
        return max(0, (ready_at if ready_at is not None else 0) - 0.25)

    def lip_aperture_span(self, *, ready_at=None):
        openings = self.aperture_samples(ready_at)
        if len(openings) < 6:
            return 0.0
        low, high = np.percentile(openings, [10, 90])
        return float(high - low)

    def aperture_samples(self, ready_at):
        start = bisect_left(self._mouth_opening_times, self.capture_boundary(ready_at))
        return self._mouth_openings[start:]

    def lip_motion_travel(self, *, ready_at=None):
        openings = self.aperture_samples(ready_at)
        if len(openings) < 6:
            return 0.0
        smoothed = np.convolve(np.pad(openings, (2, 2), mode="edge"),
                               np.array([1, 2, 3, 2, 1]) / 9, mode="valid")
        low, high = np.percentile(smoothed, [10, 90])
        # A single open-close movement travels about twice its aperture span.
        return float(np.abs(np.diff(smoothed)).sum() / max(high - low, 1e-5))

    def duration(self):
        return self.timestamps[-1] - self.timestamps[0] if self.timestamps else 0

    def tracking_visible(self):
        recent = self.anchors[-6:]
        return sum(anchor is not None for anchor in recent) >= 4 if len(recent) == 6 else None

    def prepare(self, *, ready_at=None):
        start = bisect_left(self.timestamps, self.capture_boundary(ready_at))
        timestamps = self.timestamps[start:]
        count = len(timestamps)
        if count < 2 or timestamps[-1] - timestamps[0] < 0.35:
            raise InsufficientVideo("Wait for the recording indicator. Capture at least half a second.",
                                    hint="Recording too short")
        gaps = np.diff(timestamps)
        if gaps.max() > 0.25 or timestamps[-1] - timestamps[0] > (count - 1) * 0.1001:
            raise InsufficientVideo("The camera paused or supplied too few frames. Try recording again.",
                                    hint="Camera frames missing")
        found = sum(anchor is not None for anchor in self.anchors[start:])
        if found / count < 0.7:
            raise InsufficientVideo("Keep your whole face in frame and try more even light.",
                                    hint="Face tracking lost")
        indices = self.visual.reader.resample(timestamps, count)
        rois = self.visual.mouth_rois([self.grays[start + i] for i in indices],
                                     [self.anchors[start + i] for i in indices])
        if rois is None:
            raise InsufficientVideo("Face the camera and keep your lips visible throughout the take.",
                                    hint="Mouth not visible")
        return rois, count, found


class VisualReader:
    def __init__(self, runtime, beam, encoder_device="cpu"):
        engine = runtime.resolve() / "engine"
        if not (engine / "models" / "vsr" / "model.pth").is_file():
            raise ValueError("run scripts/setup-visual.sh first")
        sys.path.insert(0, str(engine))
        import cv2
        import torch
        from lipflow.face import FaceTracker, mouth_rois
        from lipflow.vsr import LipReader

        if encoder_device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("Metal encoder unavailable; use --encoder-device cpu")
        torch.set_num_threads(2)
        self.cv = cv2
        self.tracker = FaceTracker
        self.mouth_rois = mouth_rois
        self.reader = LipReader(device=encoder_device, beam_size=beam, use_lm=False, personal=False)

    def resize(self, frame):
        height, width = frame.shape[:2]
        if max(height, width) <= 640:
            return frame
        scale = 640 / max(height, width)
        return self.cv.resize(frame, (round(width * scale), round(height * scale)),
                              interpolation=self.cv.INTER_AREA)

    def load_ctc_head(self, path):
        import numpy as np
        import torch

        head = self.reader.model.ctc.ctc_lo
        parameters = {}
        with np.load(path, allow_pickle=False) as trained:
            ctc_weight = float(trained["ctc_weight"].item())
            if not 0 <= ctc_weight <= 1:
                raise ValueError("invalid adapted CTC weight")
            for name, parameter in head.state_dict().items():
                values = trained[name]
                if (values.shape != tuple(parameter.shape)
                        or not np.issubdtype(values.dtype, np.floating)
                        or not np.isfinite(values).all()):
                    raise ValueError(f"incompatible adapted CTC parameter {name}")
                parameters[name] = torch.from_numpy(values).to(parameter)
        head.load_state_dict(parameters)
        self.reader.beam.weights.update(ctc=ctc_weight, decoder=1 - ctc_weight)

    def take(self):
        return VisualTake(self)

    def prepare(self, frames):
        with self.take() as take:
            for elapsed, frame in frames:
                take.add(elapsed, frame)
            return take.prepare()

    def read(self, frames):
        return self.decode(self.prepare(frames))

    def finish(self, take):
        return self.decode(take.prepare())

    def decode(self, prepared, *, nbest=1):
        rois, frame_count, found = prepared
        if nbest == 1:
            text, elapsed = self.reader.read(rois)
            alternatives = []
        else:
            start = time.monotonic()
            candidates = self.reader.beam_search(self.reader.encode(rois), nbest=nbest)
            text, *alternatives = candidates or [""]
            elapsed = time.monotonic() - start
        result = {"text": text, "frames": frame_count, "face_frames": found,
                  "inference_seconds": round(elapsed, 3), "input": "video-only"}
        if alternatives:
            result["alternatives"] = alternatives
        return result


def file_frames(cv, path, start, duration):
    capture = cv.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video {path}")
        fps = capture.get(cv.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("video has no usable frame rate")
        if start and not capture.set(cv.CAP_PROP_POS_MSEC, start * 1000):
            raise ValueError("could not seek to the requested start")
        for index in range(math.ceil(duration * fps)):
            ok, frame = capture.read()
            if not ok:
                return
            yield index / fps, frame
    finally:
        capture.release()


def open_camera(cv, device):
    capture = cv.VideoCapture(device)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"cannot open camera {device}; check camera access for the terminal")
    capture.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    return capture


def camera_loop(reader, device, duration, side_device=None):
    cv = reader.cv
    title = "OpenSilence"
    capture = open_camera(cv, device)
    side = None
    recording = ExitStack()
    take = other = None
    started = None
    transcript = ""
    status = "Space: record / finish   C: copy   Esc: quit"
    try:
        if side_device is not None:
            side = open_camera(cv, side_device)
        while True:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("camera stopped delivering video")
            now = time.monotonic()
            frame = reader.resize(frame)
            if started is not None:
                take.add(now - started, frame)
            preview = cv.flip(frame, 1)
            if side is not None:
                side_ok, side_frame = side.read()
                if side_ok:
                    side_now = time.monotonic() if started is not None else None
                    side_frame = reader.resize(side_frame)
                    if started is not None:
                        other.add(side_now - started, side_frame)
                    height, width = preview.shape[:2]
                    inset_width, inset_height = max(1, width // 3), max(1, height // 3)
                    inset = cv.resize(cv.flip(side_frame, 1), (inset_width, inset_height))
                    preview[-inset_height:, -inset_width:] = inset
            cv.putText(preview, status, (12, 32), cv.FONT_HERSHEY_SIMPLEX, .55,
                       (80, 240, 140), 2)
            for index, line in enumerate(textwrap.wrap(transcript, width=52)[:4]):
                cv.putText(preview, line, (12, 68 + index * 24), cv.FONT_HERSHEY_SIMPLEX, .5,
                           (255, 255, 255), 2)
            cv.imshow(title, preview)
            key = cv.waitKey(1) & 0xff
            if key == 27:
                return
            if key == ord("c") and transcript and sys.platform == "darwin":
                subprocess.run(["pbcopy"], input=transcript, text=True, check=True)
                status = "Copied   Space: record another"
            if started is None and key == ord(" "):
                take = recording.enter_context(reader.take())
                if side is not None:
                    other = recording.enter_context(reader.take())
                started = now
                transcript = ""
                status = "Recording video   Space: finish"
                continue
            if started is not None and (key == ord(" ") or now - started >= duration):
                try:
                    if side is None:
                        result = reader.finish(take)
                    else:
                        result = reader.finish(take, other, side_usable=other.duration() >= .7 * take.duration())
                    transcript = result["text"]
                    print(json.dumps(result, ensure_ascii=False), flush=True)
                    status = ("Text in terminal   C: copy   Space: record" if transcript
                              else "No match   Space: record another")
                except ValueError as exc:
                    print(f"opensilence: {exc}", file=sys.stderr, flush=True)
                    status = "Try again   Space: record"
                recording.close()
                take = other = None
                started = None
            try:
                if cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                    return
            except cv.error:
                return
    finally:
        recording.close()
        capture.release()
        if side is not None:
            side.release()
        cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--beam", type=int, default=12)
    parser.add_argument("--encoder-device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--ctc-head", type=Path)
    commands = parser.add_subparsers(dest="mode", required=True)
    file = commands.add_parser("file")
    file.add_argument("video", type=Path)
    file.add_argument("--start", type=float, default=0)
    file.add_argument("--seconds", type=float, default=10)
    camera = commands.add_parser("camera")
    camera.add_argument("--device", type=int, default=0)
    camera.add_argument("--seconds", type=float, default=8)
    args = parser.parse_args()
    if not 1 <= args.beam <= 40 or not 0.5 <= args.seconds <= 12:
        parser.error("use 1–40 beams and a segment length of 0.5–12 seconds")
    if args.mode == "file" and (not math.isfinite(args.start) or args.start < 0):
        parser.error("--start must be finite and nonnegative")
    try:
        reader = VisualReader(args.runtime, args.beam, args.encoder_device)
        if args.ctc_head is not None:
            reader.load_ctc_head(args.ctc_head)
        if args.mode == "camera":
            camera_loop(reader, args.device, args.seconds)
        else:
            result = reader.read(file_frames(reader.cv, args.video, args.start, args.seconds))
            print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError, ModuleNotFoundError) as exc:
        parser.exit(2, f"opensilence: {exc}\n")


if __name__ == "__main__":
    main()
