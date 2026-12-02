import io
import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from opensilence.headphone_motion import MotionStream


class HeadphoneMotionTest(TestCase):
    def stream(self, offsets):
        lines = [json.dumps({"timestamp": 20 + offset, "received": 1000 + offset,
                             "values": [offset] * 6}) for offset in offsets]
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
