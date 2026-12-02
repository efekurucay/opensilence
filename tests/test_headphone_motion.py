import io
import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from opensilence.headphone_motion import MotionStream


class HeadphoneMotionTest(TestCase):
    def stream(self, offsets, jitter=lambda _: 0, location=lambda _: None):
        lines = [json.dumps({"timestamp": 20 + offset, "received": 1000 + offset + jitter(i),
                             "values": [offset] * 6, "location": location(i)})
                 for i, offset in enumerate(offsets)]
        stream = MotionStream(SimpleNamespace(stdout=io.StringIO("\n".join(lines))))
        stream.reader.join()
        return stream

    def test_stream_aligns_motion_on_camera_clock(self):
        offsets = np.arange(40) / 25
        stream = self.stream(offsets)
        times, values, rate = stream.window(1000.12, 1001.32)
        self.assertAlmostEqual(times[0], 0)
        self.assertAlmostEqual(times[-1], 1.2)
        self.assertEqual(values.shape, (31, 6))
        self.assertAlmostEqual(rate, 25)

    def test_stream_rejects_interrupted_capture(self):
        stream = self.stream([*np.arange(12) / 25, *np.arange(23, 39) / 25])
        with self.assertRaisesRegex(ValueError, "continuously cover"):
            stream.window(1000, 1001.50)

    def test_arrival_jitter_keeps_sensor_intervals(self):
        offsets = np.arange(40) / 25
        stream = self.stream(offsets, jitter=lambda i: .012 if i % 2 else -.012)
        times, values, rate = stream.window(1000.12, 1001.28)
        np.testing.assert_allclose(np.diff(times), .04, atol=1e-10)
        self.assertAlmostEqual(times[0], 0)
        self.assertAlmostEqual(times[-1], 1.16)
        self.assertAlmostEqual(rate, 25)
        self.assertEqual(len(times), len(values))

    def test_stream_rejects_change_of_ear(self):
        stream = self.stream(np.arange(40) / 25, location=lambda i: "left" if i < 20 else "right")
        with self.assertRaisesRegex(ValueError, "changed ears"):
            stream.window(1000.12, 1001.28)
        times, _, _ = stream.window(1000.12, 1000.6)
        self.assertEqual(len(times), 13)
