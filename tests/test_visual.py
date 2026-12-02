import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from opensilence.visual import InsufficientVideo, VisualReader, VisualTake, camera_loop, file_frames


class VisualTakeTimingTest(unittest.TestCase):
    def setUp(self):
        self.visual = SimpleNamespace(
            tracker=Mock(),
            reader=SimpleNamespace(resample=lambda timestamps, count: range(count)),
            mouth_rois=lambda grays, anchors: grays,
        )
        self.take = VisualTake(self.visual)

    def supply(self, times, anchors):
        self.take.timestamps = times
        self.take.grays = times
        self.take.anchors = anchors

    def test_camera_warmup_is_excluded_with_quarter_second_context(self):
        times = [i * .04 for i in range(50)]
        self.supply(times, [None] * 30 + [object()] * 20)
        with self.assertRaisesRegex(InsufficientVideo, "whole face"):
            self.take.prepare()
        rois, count, found = self.take.prepare(ready_at=1.4)
        self.assertEqual(rois[0], 1.16)
        self.assertEqual((count, found), (21, 20))

    def test_duration_and_frame_coverage_are_checked_separately(self):
        self.supply([.8, .84, .88, .92], [object()] * 4)
        with self.assertRaisesRegex(InsufficientVideo, "half a second"):
            self.take.prepare()
        self.supply([0, .92], [object()] * 2)
        with self.assertRaisesRegex(InsufficientVideo, "camera paused"):
            self.take.prepare()
        self.supply([i * .1 for i in range(7)], [object()] * 7)
        self.assertEqual(self.take.prepare()[1:], (7, 7))

    def test_mouth_aperture_uses_same_capture_boundary(self):
        self.take._mouth_opening_times = [i * .1 for i in range(18)]
        self.take._mouth_openings = [0, .9] * 6 + [.4] * 6
        self.assertGreater(self.take.lip_aperture_span(), .5)
        self.assertEqual(self.take.lip_aperture_span(ready_at=1.45), 0)

    def test_motion_travel_distinguishes_one_opening_from_repeated_movements(self):
        opening = [0] * 5 + [.1, .2, .3] + [.4] * 5 + [.3, .2, .1] + [0] * 5
        self.take._mouth_opening_times = [i / 30 for i in range(len(opening) * 3)]
        self.take._mouth_openings = opening
        self.assertLess(self.take.lip_motion_travel(), 3.23)
        self.take._mouth_openings = opening * 3
        self.assertGreater(self.take.lip_motion_travel(), 3.23)

    def test_center_tracking_reacquires_and_preserves_frame_coordinates(self):
        full = self.take.detector
        centered = Mock()
        self.visual.tracker.return_value = centered
        self.visual.cv = Mock()
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        face = SimpleNamespace(anchors=np.full((4, 2), 20, dtype=np.float32), mouth_open=.3)
        full.detect.side_effect = [None, None, None, face]
        centered.detect.side_effect = [face, None, None, None]
        for i in range(2):
            self.assertIsNone(self.take.track_face(frame, 40 * i))
        self.assertEqual(self.visual.tracker.call_count, 1)
        anchors, aperture = self.take.track_face(frame, 80)
        np.testing.assert_array_equal(anchors, np.full((4, 2), 48))
        self.assertEqual(aperture, .3)
        self.assertEqual(self.visual.cv.resize.call_args.args[0].shape, (130, 130, 3))
        for i in (120, 160):
            self.assertIsNone(self.take.track_face(frame, i))
        np.testing.assert_array_equal(self.take.track_face(frame, 200)[0], face.anchors)
        self.take.__exit__(None, None, None)
        full.close.assert_called_once()
        centered.close.assert_called_once()


class FileFramesTest(unittest.TestCase):
    class Take:
        def __init__(self):
            self.frames = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.frames.clear()

        def add(self, timestamp, frame):
            self.frames.append((timestamp, frame))

        def duration(self):
            return self.frames[-1][0] - self.frames[0][0]

    class Capture:
        def __init__(self, fps):
            self.fps = fps
            self.seek = None
            self.released = False

        def isOpened(self):
            return True

        def get(self, _):
            return self.fps

        def set(self, _, value):
            self.seek = value
            return True

        def read(self):
            return True, "frame"

        def release(self):
            self.released = True

    class CV:
        CAP_PROP_FPS = 1
        CAP_PROP_POS_MSEC = 2

        def __init__(self, capture):
            self.capture = capture

        def VideoCapture(self, _):
            return self.capture

    def test_file_seek_duration_and_cleanup(self):
        capture = self.Capture(4)
        received = list(file_frames(self.CV(capture), Path("fixture.mp4"), 1.5, 0.75))
        self.assertEqual(capture.seek, 1500)
        self.assertEqual([timestamp for timestamp, _ in received], [0, 0.25, 0.5])
        self.assertTrue(capture.released)

    def test_invalid_fps_releases_the_file(self):
        capture = self.Capture(float("nan"))
        with self.assertRaisesRegex(ValueError, "frame rate"):
            list(file_frames(self.CV(capture), Path("fixture.mp4"), 0, 1))
        self.assertTrue(capture.released)

    def test_camera_retains_only_the_requested_take(self):
        cv = Mock()
        capture = cv.VideoCapture.return_value
        capture.read.side_effect = [(True, frame) for frame in ("idle", "a", "b", "done")]
        cv.waitKey.side_effect = [ord(" "), 0, ord(" "), 27]
        cv.getWindowProperty.return_value = 1
        seen = []

        def recognize(take):
            seen.extend(take.frames)
            return {"text": "visual result"}

        reader = SimpleNamespace(cv=cv, resize=lambda frame: frame, take=self.Take, finish=recognize)
        with (
            patch("opensilence.visual.time.monotonic", side_effect=[0, 0.1, 0.6, 0.7]),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            camera_loop(reader, 0, 8)
        self.assertEqual(seen, [(0.1, "a"), (0.6, "b")])
        self.assertIn("visual result", output.getvalue())
        capture.release.assert_called_once()

    def test_two_cameras_supply_independently_timestamped_frames(self):
        cv = Mock()
        front, side = Mock(), Mock()
        cv.VideoCapture.side_effect = [front, side]
        front.read.return_value = True, np.full((9, 9, 3), 1)
        side.read.return_value = True, np.full((9, 9, 3), 2)
        cv.flip.side_effect = lambda frame, code: frame.copy()
        cv.resize.side_effect = lambda frame, size: frame[:size[1], :size[0]]
        cv.waitKey.side_effect = [ord(" "), 0, ord(" "), 27]
        cv.getWindowProperty.return_value = 1
        seen = []

        def recognize(front_take, side_take, *, side_usable):
            self.assertTrue(side_usable)
            frames = front_take.frames + side_take.frames
            seen.extend((timestamp, int(frame[0, 0, 0])) for timestamp, frame in frames)
            return {"text": "paired result"}

        reader = SimpleNamespace(cv=cv, resize=lambda frame: frame, take=self.Take, finish=recognize)
        with (
            patch("opensilence.visual.time.monotonic", side_effect=[0, .1, .2, .5, .6, .7]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            camera_loop(reader, 0, 8, side_device=1)
        self.assertEqual(seen, [(.1, 1), (.5, 1), (.2, 2), (.6, 2)])
        front.release.assert_called_once()
        side.release.assert_called_once()

    def test_adapted_ctc_head_loads_parameters_and_beam_weight(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("CTC test requires torch")
        head = torch.nn.Linear(2, 3)
        visual = VisualReader.__new__(VisualReader)
        visual.reader = SimpleNamespace(
            model=SimpleNamespace(ctc=SimpleNamespace(ctc_lo=head)),
            beam=SimpleNamespace(weights={"ctc": .1, "decoder": .9}),
        )
        weight = np.arange(6, dtype=np.float32).reshape(3, 2)
        bias = np.ones(3, dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ctc.npz"
            np.savez(path, ctc_weight=.65, weight=weight, bias=bias)
            visual.load_ctc_head(path)
            np.testing.assert_array_equal(head.weight.detach().numpy(), weight)
            self.assertEqual(visual.reader.beam.weights, {"ctc": .65, "decoder": .35})
            np.savez(path, ctc_weight=.2, weight=weight, bias=bias[:1])
            with self.assertRaisesRegex(ValueError, "incompatible.*bias"):
                visual.load_ctc_head(path)
            self.assertEqual(visual.reader.beam.weights["ctc"], .65)
