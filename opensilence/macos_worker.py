"""Decode camera frames from the macOS app over its private child-process pipe."""

import argparse
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

from .personal import PersonalCommands, command_counts, encode, save_example
from .visual import InsufficientVideo, VisualReader

SIZE = struct.Struct(">I")
FRAME = struct.Struct(">dHHH")
MAX_PACKET = 8 * 1024 * 1024
MAX_DURATION = 12
DICTATION_APERTURE_THRESHOLD = 0.08
DICTATION_REVIEW_TRAVEL_THRESHOLD = 3.23
PERSONAL_APERTURE_THRESHOLD = 0.025


def packets(source):
    while header := source.read(SIZE.size):
        if len(header) != SIZE.size:
            raise ValueError("incomplete packet header")
        size, = SIZE.unpack(header)
        if not 1 <= size <= MAX_PACKET:
            raise ValueError("invalid packet size")
        payload = source.read(size)
        if len(payload) != size:
            raise ValueError("incomplete packet")
        yield payload[:1], memoryview(payload)[1:]


def pixels(payload):
    if len(payload) < FRAME.size:
        raise ValueError("incomplete frame header")
    elapsed, width, height, stride = FRAME.unpack(payload[:FRAME.size])
    if not (math.isfinite(elapsed) and 0 <= elapsed <= MAX_DURATION):
        raise ValueError("invalid frame timestamp")
    if not (1 <= width <= 1920 and 1 <= height <= 1080 and stride >= width * 4
            and len(payload) - FRAME.size == height * stride):
        raise ValueError("invalid BGRA frame layout")
    image = np.ndarray((height, width, 4), dtype=np.uint8, buffer=payload,
                       offset=FRAME.size, strides=(stride, 4, 1))
    return elapsed, image


def run(source, emit, visual, commands):
    take = current = mode = label = command_matcher = None
    tracking = last_tracking = first_ready = None
    try:
        for kind, content in packets(source):
            if kind == b"F":
                if take is not None:
                    elapsed, image = pixels(content)
                    take.add(elapsed, visual.cv.cvtColor(image, visual.cv.COLOR_BGRA2BGR))
                    if last_tracking is None or elapsed - last_tracking >= 0.2:
                        visible = take.tracking_visible()
                        if visible is not None:
                            last_tracking = elapsed
                            if visible != tracking:
                                tracking = visible
                                if visible and first_ready is None:
                                    first_ready = elapsed
                                emit({"event": "tracking", "id": current, "face_visible": visible})
                continue

            if kind != b"J":
                raise ValueError("unknown packet kind")
            message = json.loads(content.tobytes())
            operation = message["op"]
            if operation == "begin":
                if take is not None:
                    raise ValueError("take already active")
                current, mode = message["id"], message["mode"]
                label = message.get("label", "").strip()
                command_matcher = message.get("command_matcher", "shift")
                tracking = last_tracking = first_ready = None
                if mode not in {"dictation", "commands", "enroll"} or (mode == "enroll" and not label):
                    raise ValueError("invalid recording mode")
                take = visual.take().__enter__()
            elif operation in {"finish", "cancel"} and take is not None and message["id"] == current:
                try:
                    if operation == "cancel":
                        emit({"event": "cancelled", "id": current})
                        continue
                    if mode == "commands" and len(command_counts(commands)) < 2:
                        raise InsufficientVideo("Teach two different commands before using Personal Commands.",
                                                hint="Teach a second command")
                    prepared = take.prepare(ready_at=first_ready)
                    aperture = take.lip_aperture_span(ready_at=first_ready)
                    if mode == "dictation":
                        if aperture < DICTATION_APERTURE_THRESHOLD:
                            raise InsufficientVideo(
                                "Not enough visible lip movement. Face the camera and mouth the words again.",
                                hint="Not enough lip movement",
                            )
                        result = visual.decode(prepared, nbest=3)
                        if take.lip_motion_travel(ready_at=first_ready) < DICTATION_REVIEW_TRAVEL_THRESHOLD:
                            result["requires_review"] = True
                    elif aperture < PERSONAL_APERTURE_THRESHOLD:
                        hint = "Not enough lip movement"
                        message = "Wait for the prompt, then form the phrase with clear lip movement."
                        if mode == "enroll":
                            raise InsufficientVideo(message, hint=hint)
                        result = {"text": "", "accepted": False, "hint": hint, "message": message}
                    else:
                        features, metadata = encode(visual, prepared)
                        if mode == "enroll":
                            save_example(commands, label, features)
                            counts = command_counts(commands)
                            result = {"label": label, "saved": True, "command_count": len(counts),
                                      "command_labels": sorted(counts), "examples_for_label": counts[label],
                                      **metadata}
                        else:
                            model = PersonalCommands.load(commands, matcher=command_matcher)
                            result = {**model.predict(features), **metadata}
                    emit({"event": "result", "id": current, "mode": mode, **result})
                except (OSError, ValueError, KeyError) as exc:
                    error = {"event": "error", "id": current, "message": str(exc)}
                    if isinstance(exc, InsufficientVideo) and exc.hint:
                        error["hint"] = exc.hint
                    emit(error)
                finally:
                    take.__exit__(None, None, None)
                    take = None
    finally:
        if take is not None:
            take.__exit__(None, None, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--commands", type=Path, required=True)
    parser.add_argument("--encoder-device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--ctc-head", type=Path)
    args = parser.parse_args()

    def emit(message):
        print(json.dumps(message, ensure_ascii=False), flush=True)

    try:
        device = "cpu"
        if args.encoder_device == "auto":
            try:
                visual = VisualReader(args.runtime, beam=12, encoder_device="mps")
                visual.reader.encode(np.zeros((12, 96, 96), dtype=np.uint8))
                device = "mps"
            except (RuntimeError, ValueError, NotImplementedError):
                visual = VisualReader(args.runtime, beam=12)
        else:
            visual = VisualReader(args.runtime, beam=12)
        if args.ctc_head is not None:
            visual.load_ctc_head(args.ctc_head)
        try:
            counts = command_counts(args.commands)
            inventory = {"command_count": len(counts), "command_labels": sorted(counts)}
        except (OSError, ValueError, KeyError) as exc:
            inventory = {"message": f"Could not read command examples: {exc}"}
        emit({"event": "ready", "device": device, **inventory})
        run(sys.stdin.buffer, emit, visual, args.commands)
    except (OSError, RuntimeError, ValueError, KeyError, ModuleNotFoundError) as exc:
        emit({"event": "fatal", "message": str(exc)})
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
