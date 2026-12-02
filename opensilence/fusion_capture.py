"""Collect one paired mouth-video and acoustic-echo take on a laptop."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from .echo import (
    CARRIER_GUARD, RATE, STEP, carrier_features, carrier_stimulus, echo_features, stimulus,
    tone_levels, tone_stimulus,
)
from .protocol import Header, write_recording
from .visual import file_frames


def aligner(runtime):
    engine = runtime.resolve() / "engine"
    if not (engine / "models" / "face_landmarker.task").is_file():
        raise ValueError("run scripts/setup-visual.sh first")
    sys.path.insert(0, str(engine))
    import cv2
    from lipflow.face import FaceTracker, mouth_rois
    return cv2, FaceTracker, mouth_rois


def camera_features(frames, runtime):
    cv, face_tracker, mouth_rois = aligner(runtime)
    tracker = face_tracker()
    times, images, anchors = [], [], []
    try:
        for timestamp, frame in frames:
            height, width = frame.shape[:2]
            if max(height, width) > 640:
                factor = 640 / max(height, width)
                frame = cv.resize(frame, (round(width * factor), round(height * factor)),
                                  interpolation=cv.INTER_AREA)
            landmark = tracker.detect(frame, round(timestamp * 1000))
            times.append(timestamp)
            anchors.append(landmark.anchors if landmark else None)
            images.append(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))
    finally:
        tracker.close()
    if len(times) < 2 or sum(anchor is not None for anchor in anchors) / len(times) < 0.7:
        raise ValueError("could not track the mouth throughout the take")
    patches = mouth_rois(images, anchors)
    matrix = np.stack([cv.resize(patch, (12, 12), interpolation=cv.INTER_AREA).ravel()
                       for patch in patches]).astype(np.float32) / 255
    return times, matrix


def save_take(args, times, video, sensor, route, *, sensor_times=None, sensor_feature="delay",
              sensor_offset=0):
    directory, stem = args.directory, args.take
    paths = [directory / modality / f"{stem}.jsonl" for modality in ("video", "sensor")]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
    video_timebase = "dataset" if args.mode == "import-cameras" else "host-receive"
    video_header = Header("mouth-crop", "features", [f"pixel-{i}" for i in range(video.shape[1])],
                          [], args.speaker, args.session, args.prompt, video_timebase,
                          articulation=args.articulation)
    write_recording(paths[0], video_header,
                    ((round(t * 1e9), row) for t, row in zip(times, video, strict=True)))
    if sensor is None:
        return
    try:
        sensor_header = Header(route, "features", [f"{sensor_feature}-{i}" for i in range(sensor.shape[1])],
                               [], args.speaker, args.session, args.prompt,
                               "device" if sensor_times is None else "dataset",
                               rate_hz=25 if sensor_times is None else None,
                               articulation=args.articulation)
        if sensor_times is None:
            sensor_times = (sensor_offset + i / 25 for i in range(len(sensor)))
        write_recording(paths[1], sensor_header,
                        ((round(t * 1e9), row)
                         for t, row in zip(sensor_times, sensor, strict=True)))
    except BaseException:
        paths[0].unlink()
        raise


def capture(args, audio):
    cv, _, _ = aligner(args.runtime)
    camera = cv.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise ValueError("cannot open camera; check terminal camera permission")
    title = "OpenSilence fusion"
    camera.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    start = None
    frames = []
    probe = (carrier_stimulus(args.seconds) if args.probe == "carrier"
             else stimulus(args.seconds, args.low_hz))
    try:
        while start is None or time.monotonic() - start < args.seconds:
            ok, frame = camera.read()
            now = time.monotonic()
            if not ok:
                raise ValueError("camera stopped delivering frames")
            if start is not None:
                frames.append((now - start, frame))
            preview = cv.flip(frame, 1)
            message = "Recording" if start is not None else "Space: capture   Esc: cancel"
            cv.putText(preview, message, (12, 28), cv.FONT_HERSHEY_SIMPLEX, .65,
                       (100, 240, 100), 2)
            cv.imshow(title, preview)
            key = cv.waitKey(1) & 0xff
            if key == 27:
                return
            try:
                if cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                    return
            except cv.error:
                return
            if start is None and key == ord(" "):
                samples = audio.playrec(probe, samplerate=RATE, channels=1,
                                        device=(args.input, args.output), blocking=False)
                start = time.monotonic()
        status = audio.wait()
        if status:
            raise ValueError(f"audio timing failed: {status}")
    finally:
        audio.stop()
        camera.release()
        cv.destroyAllWindows()
    times, video = camera_features(frames, args.runtime)
    result = {"take": args.take, "video_frames": len(times)}
    try:
        sensor, quality = analyze_probe(samples[:, 0], args)
        result.update(echo_frames=len(sensor), **quality)
    except ValueError as exc:
        if not args.allow_camera_only:
            raise
        sensor = None
        result.update(echo_frames=0, camera_only_reason=str(exc))
    source = "laptop-carrier" if args.probe == "carrier" else f"laptop-echo-{args.low_hz}"
    route = "|".join([source, audio.query_devices(args.input)["name"],
                      audio.query_devices(args.output)["name"]])
    save_take(args, times, video, sensor, route,
              sensor_feature="carrier" if args.probe == "carrier" else "delay",
              sensor_offset=CARRIER_GUARD * STEP / RATE if args.probe == "carrier" else 0)
    print(json.dumps(result))


def analyze_probe(samples, args):
    if args.probe == "carrier":
        sensor, quality = carrier_features(samples)
        return sensor, {"carriers": quality}
    sensor, quality, contrast = echo_features(samples, args.low_hz)
    return sensor, {"probe_correlation": quality, "probe_contrast_db": contrast}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("devices", help="list devices without activating a microphone")
    bench = commands.add_parser("audio-check", help="test the probe return without camera capture")
    tones = commands.add_parser("tone-check", help="measure direct tone coupling without saving audio")
    take = commands.add_parser("capture", help="capture a single take after a Space key press")
    dual = commands.add_parser("import-cameras", help="pair bounded clips from a Mac and phone")
    for command in (bench, take, tones):
        command.add_argument("--input", type=int, required=True, help="input device index")
        command.add_argument("--output", type=int, required=True, help="output device index")
    for command in (bench, take):
        command.add_argument("--probe", choices=("chirp", "carrier"), default="chirp")
        command.add_argument("--low-hz", type=int, choices=(12000, 15000, 18000), default=18000,
                             help="start frequency of the 3 kHz sweep; lower bands are audible")
    take.add_argument("--camera", type=int, default=0)
    take.add_argument("--allow-camera-only", action="store_true",
                      help="keep only video features if the acoustic probe is too weak")
    dual.add_argument("--front", type=Path, required=True)
    dual.add_argument("--side", type=Path, required=True)
    dual.add_argument("--front-start", type=float, default=0)
    dual.add_argument("--side-start", type=float, default=0)
    for command in (take, dual):
        command.add_argument("directory", type=Path)
        command.add_argument("take")
        command.add_argument("--runtime", type=Path, default=Path("runs/visual"))
        command.add_argument("--seconds", type=float, default=3)
        command.add_argument("--speaker", required=True)
        command.add_argument("--session", required=True)
        command.add_argument("--prompt", required=True)
        command.add_argument("--articulation", choices=("silent", "control"), default="silent")
    args = parser.parse_args()
    import sounddevice as audio

    try:
        if args.mode == "devices":
            print(audio.query_devices())
        elif args.mode == "tone-check":
            samples = audio.playrec(tone_stimulus(), samplerate=RATE, channels=1,
                                    device=(args.input, args.output), blocking=True)
            print(json.dumps({"samplerate_hz": RATE, "tones": tone_levels(samples[:, 0])}))
        elif args.mode == "audio-check":
            probe = carrier_stimulus(4) if args.probe == "carrier" else stimulus(1.5, args.low_hz)
            samples = audio.playrec(probe, samplerate=RATE, channels=1,
                                    device=(args.input, args.output), blocking=True)
            profile, quality = analyze_probe(samples[:, 0], args)
            print(json.dumps({"echo_frames": len(profile), **quality}))
        elif (Path(args.take).name != args.take or args.take in {"", ".", ".."}
              or not 1 <= args.seconds <= 6):
            parser.error("use a take filename and a duration of 1–6 seconds")
        elif args.mode == "import-cameras":
            if any(not np.isfinite(t) or t < 0 for t in (args.front_start, args.side_start)):
                parser.error("video start times must be finite and nonnegative")
            cv, _, _ = aligner(args.runtime)
            front_times, front = camera_features(
                file_frames(cv, args.front, args.front_start, args.seconds), args.runtime,
            )
            side_times, side = camera_features(
                file_frames(cv, args.side, args.side_start, args.seconds), args.runtime,
            )
            save_take(args, front_times, front, side, "mouth-crop-side",
                      sensor_times=side_times, sensor_feature="pixel")
            print(json.dumps({"take": args.take, "front_frames": len(front),
                              "side_frames": len(side)}))
        else:
            capture(args, audio)
    except (OSError, ValueError, audio.PortAudioError) as exc:
        parser.exit(2, f"opensilence: {exc}\n")


if __name__ == "__main__":
    main()
