import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from opensilence.macos_worker import FRAME, SIZE, packets, pixels, run
from opensilence.personal import PersonalCommands
from opensilence.visual import InsufficientVideo


def packet(data):
    return SIZE.pack(len(data)) + data


def control(op, take="one", **fields):
    return packet(b"J" + json.dumps({"op": op, "id": take, **fields}).encode())


def frame(elapsed=0.5):
    return packet(b"F" + FRAME.pack(elapsed, 2, 2, 12) + bytes(range(24)))


class FakeTake:
    def __init__(self, visual):
        self.visual = visual
        self.frames = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def add(self, timestamp, image):
        self.frames.append((timestamp, image))

    def prepare(self, *, ready_at=None):
        self.ready_at = ready_at
        if not self.frames:
            raise InsufficientVideo("record a longer clip")
        return self.frames, len(self.frames), len(self.frames)

    def lip_aperture_span(self, *, ready_at=None):
        return self.visual.aperture

    def lip_motion_travel(self, *, ready_at=None):
        return self.visual.travel

    def tracking_visible(self):
        return self.visual.face_visible if len(self.frames) >= 6 else None


class FakeVisual:
    def __init__(self):
        self.takes = []
        self.aperture = 0.2
        self.travel = 4.0
        self.face_visible = True
        self.cv = SimpleNamespace(COLOR_BGRA2BGR=1, cvtColor=lambda image, _: image[..., :3])
        self.reader = SimpleNamespace(encode=lambda _: SimpleNamespace(
            numpy=lambda: np.array([[1.0, 0.3], [0.2, 1.0]], dtype=np.float32)
        ))

    def take(self):
        take = FakeTake(self)
        self.takes.append(take)
        return take

    def decode(self, prepared, *, nbest=1):
        image = prepared[0][0][1]
        return {"text": "test phrase", "frames": prepared[1], "width": image.shape[1],
                "alternatives": ["second guess", "third guess"][:nbest - 1]}


class WorkerTest(unittest.TestCase):
    def test_frames_observe_stride_without_copying_padding(self):
        kind, data = next(packets(io.BytesIO(frame())))
        self.assertEqual(kind, b"F")
        timestamp, matrix = pixels(data)
        self.assertEqual(timestamp, 0.5)
        self.assertEqual(matrix.shape, (2, 2, 4))
        self.assertEqual(matrix[1, 0].tolist(), [12, 13, 14, 15])

    def test_truncated_and_nonfinite_payloads_fail(self):
        with self.assertRaisesRegex(ValueError, "incomplete packet"):
            list(packets(io.BytesIO(frame()[:-1])))
        with self.assertRaisesRegex(ValueError, "invalid packet size"):
            list(packets(io.BytesIO(struct.pack(">I", 16_777_216))))
        _, data = next(packets(io.BytesIO(frame(float("nan")))))
        with self.assertRaisesRegex(ValueError, "timestamp"):
            pixels(data)

    def test_cancel_and_finish_do_not_decode_the_wrong_take(self):
        content = (control("begin", mode="dictation") + frame() + control("cancel")
                   + control("begin", "two", mode="dictation")
                   + control("finish", "one") + frame() + control("finish", "two"))
        events = []
        visual = FakeVisual()
        run(io.BytesIO(content), events.append, visual, Path("."))
        self.assertEqual(events[0], {"event": "cancelled", "id": "one"})
        self.assertEqual(events[1], {"event": "result", "id": "two", "mode": "dictation",
                                     "text": "test phrase", "frames": 1, "width": 2,
                                     "alternatives": ["second guess", "third guess"]})
        self.assertTrue(all(take.closed for take in visual.takes))

    def test_teaching_keeps_label_and_embedding_locally(self):
        events = []
        content = control("begin", mode="enroll", label=" ışığı aç ") + frame() + control("finish")
        with tempfile.TemporaryDirectory() as folder:
            commands = Path(folder)
            run(io.BytesIO(content), events.append, FakeVisual(), commands)
            self.assertTrue(events[0]["saved"])
            self.assertEqual(events[0]["label"], "ışığı aç")
            self.assertEqual(events[0]["command_count"], 1)
            self.assertEqual(events[0]["examples_for_label"], 1)
            with np.load(next(commands.glob("*.npz")), allow_pickle=False) as data:
                self.assertEqual(data["label"].item(), "ışığı aç")
                self.assertEqual(data["trajectory"].shape, (32, 2))
            with self.assertRaisesRegex(ValueError, "at least two"):
                PersonalCommands.load(commands)

    def test_one_distinct_command_has_actionable_error(self):
        events = []
        with tempfile.TemporaryDirectory() as folder:
            commands = Path(folder)
            sample = control("begin", mode="enroll", label="ışığı aç") + frame() + control("finish")
            query = control("begin", "query", mode="commands") + frame() + control("finish", "query")
            run(io.BytesIO(sample + sample + sample + query), events.append, FakeVisual(), commands)
        self.assertEqual(events[2]["examples_for_label"], 3)
        self.assertEqual(events[2]["command_count"], 1)
        self.assertEqual(events[3]["hint"], "Teach a second command")
        self.assertEqual(events[3]["id"], "query")

    def test_tracking_only_emits_on_change_before_result(self):
        events = []
        content = control("begin", mode="dictation")
        content += b"".join(frame(i / 25) for i in range(15)) + control("finish")
        run(io.BytesIO(content), events.append, FakeVisual(), Path("."))
        self.assertEqual(events[0], {"event": "tracking", "id": "one", "face_visible": True})
        self.assertEqual(events[1]["event"], "result")

    def test_short_take_returns_recoverable_error(self):
        events = []
        content = control("begin", mode="dictation") + control("finish")
        visual = FakeVisual()
        run(io.BytesIO(content), events.append, visual, Path("."))
        self.assertEqual(events, [{"event": "error", "id": "one", "message": "record a longer clip"}])
        self.assertTrue(visual.takes[0].closed)

    def test_still_dictation_is_recoverable_and_is_never_decoded(self):
        events = []
        content = control("begin", mode="dictation") + frame() + control("finish")
        visual = FakeVisual()
        visual.aperture = 0.02
        visual.decode = self.fail
        run(io.BytesIO(content), events.append, visual, Path("."))
        self.assertEqual(events[0]["event"], "error")
        self.assertEqual(events[0]["id"], "one")
        self.assertIn("lip movement", events[0]["message"])
        self.assertTrue(visual.takes[0].closed)

    def test_low_variation_dictation_keeps_a_review_draft(self):
        events = []
        content = control("begin", mode="dictation") + frame() + control("finish")
        visual = FakeVisual()
        visual.travel = 2.0
        run(io.BytesIO(content), events.append, visual, Path("."))
        self.assertEqual(events[0]["text"], "test phrase")
        self.assertTrue(events[0]["requires_review"])
        self.assertEqual(len(events[0]["alternatives"]), 2)

    def test_still_personal_takes_are_rejected_without_saving_or_predicting(self):
        visual = FakeVisual()
        events = []
        with tempfile.TemporaryDirectory() as folder:
            commands = Path(folder)
            sample = control("begin", mode="enroll", label="kapat") + frame() + control("finish")
            second = control("begin", mode="enroll", label="aç") + frame() + control("finish")
            run(io.BytesIO(sample + second), events.append, visual, commands)
            visual.aperture = 0.01
            visual.reader.encode = self.fail
            query = control("begin", mode="commands") + frame() + control("finish")
            run(io.BytesIO(query + sample), events.append, visual, commands)
            self.assertEqual(len(list(commands.glob("*.npz"))), 2)
        self.assertEqual(events[2]["event"], "result")
        self.assertFalse(events[2]["accepted"])
        self.assertEqual(events[2]["text"], "")
        self.assertEqual(events[3]["hint"], "Not enough lip movement")
        self.assertEqual(events[3]["event"], "error")
