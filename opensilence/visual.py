"""Local video-only dictation using a separately installed visual checkpoint."""

import argparse
import json
import math
import subprocess
import sys
import textwrap
import time
from pathlib import Path


class InsufficientVideo(ValueError):
    """A take is too short or its face cannot be tracked."""


class VisualReader:
    def __init__(self, runtime, beam):
        engine = runtime.resolve() / "engine"
        if not (engine / "models" / "vsr" / "model.pth").is_file():
            raise ValueError("run scripts/setup-visual.sh first")
        sys.path.insert(0, str(engine))
        import cv2
        import torch
        from lipflow.face import FaceTracker, mouth_rois
        from lipflow.vsr import LipReader

        torch.set_num_threads(2)
        self.cv = cv2
        self.tracker = FaceTracker
        self.mouth_rois = mouth_rois
        self.reader = LipReader(device="cpu", beam_size=beam, use_lm=False, personal=False)

    def resize(self, frame):
        height, width = frame.shape[:2]
        if max(height, width) <= 640:
            return frame
        scale = 640 / max(height, width)
        return self.cv.resize(frame, (round(width * scale), round(height * scale)),
                              interpolation=self.cv.INTER_AREA)

    def prepare(self, frames):
        tracker = self.tracker()
        timestamps, grays, anchors = [], [], []
        try:
            for elapsed, frame in frames:
                frame = self.resize(frame)
                detected = tracker.detect(frame, round(elapsed * 1000))
                timestamps.append(elapsed)
                grays.append(self.cv.cvtColor(frame, self.cv.COLOR_BGR2GRAY))
                anchors.append(detected.anchors if detected is not None else None)
        finally:
            tracker.close()
        if not timestamps or timestamps[-1] < 0.35:
            raise InsufficientVideo("capture at least half a second of video")
        found = sum(anchor is not None for anchor in anchors)
        if found / len(anchors) < 0.7:
            raise InsufficientVideo("face tracking covered less than 70% of frames; face the camera")
        indices = self.reader.resample(timestamps, len(timestamps))
        rois = self.mouth_rois([grays[i] for i in indices], [anchors[i] for i in indices])
        if rois is None:
            raise InsufficientVideo("could not extract the mouth region")
        return rois, len(timestamps), found

    def read(self, frames):
        rois, frame_count, found = self.prepare(frames)
        text, elapsed = self.reader.read(rois)
        return {"text": text, "frames": frame_count, "face_frames": found,
                "inference_seconds": round(elapsed, 3), "input": "video-only"}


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
    frames, side_frames = [], []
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
                frames.append((now - started, frame))
            preview = cv.flip(frame, 1)
            if side is not None:
                side_ok, side_frame = side.read()
                if side_ok:
                    side_frame = reader.resize(side_frame)
                    if started is not None:
                        side_frames.append((time.monotonic() - started, side_frame))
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
                started = now
                transcript = ""
                status = "Recording video   Space: finish"
                continue
            if started is not None and (key == ord(" ") or now - started >= duration):
                try:
                    if side is None:
                        result = reader.read(frames)
                    else:
                        if side_frames and (side_frames[-1][0] - side_frames[0][0]
                                            < 0.7 * (frames[-1][0] - frames[0][0])):
                            side_frames.clear()
                        result = reader.read(frames, side_frames)
                    transcript = result["text"]
                    print(json.dumps(result, ensure_ascii=False), flush=True)
                    status = ("Text in terminal   C: copy   Space: record" if transcript
                              else "No match   Space: record another")
                except ValueError as exc:
                    print(f"opensilence: {exc}", file=sys.stderr, flush=True)
                    status = "Try again   Space: record"
                frames.clear()
                side_frames.clear()
                started = None
            try:
                if cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                    return
            except cv.error:
                return
    finally:
        capture.release()
        if side is not None:
            side.release()
        cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runs/visual"))
    parser.add_argument("--beam", type=int, default=12)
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
        reader = VisualReader(args.runtime, args.beam)
        if args.mode == "camera":
            camera_loop(reader, args.device, args.seconds)
        else:
            result = reader.read(file_frames(reader.cv, args.video, args.start, args.seconds))
            print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        parser.exit(2, f"opensilence: {exc}\n")


if __name__ == "__main__":
    main()
