import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from opensilence.acoustic import inspect_wav


class AcousticProbeTest(unittest.TestCase):
    def write_wav(self, path, rate, values):
        with wave.open(str(path), "wb") as audio:
            audio.setparams((values.shape[1], 2, rate, 0, "NONE", "not compressed"))
            audio.writeframes(values.astype("<i2").tobytes())

    def test_detects_passband_in_selected_channel(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "capture.wav"
            rate = 48_000
            time = np.arange(8192) / rate
            low = 6000 * np.sin(2 * np.pi * 2000 * time)
            high = 6000 * np.sin(2 * np.pi * 21_500 * time)
            self.write_wav(path, rate, np.column_stack([low, high]))
            result = inspect_wav(path, channel=1)
            self.assertEqual(result["averaged_windows"], 2)
            self.assertAlmostEqual(result["bands"][1]["power_dbfs"], -17.76, places=1)
            self.assertLess(inspect_wav(path)["bands"][1]["power_dbfs"], -60)
            with self.assertRaisesRegex(ValueError, "channel must"):
                inspect_wav(path, channel=2)

    def test_low_rate_cannot_measure_band(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "voice-route.wav"
            self.write_wav(path, 16_000, np.zeros((8192, 1)))
            result = inspect_wav(path)
            self.assertEqual(result["nyquist_hz"], 8000)
            self.assertTrue(all(not band["covered_by_sample_rate"] for band in result["bands"]))
            self.assertTrue(all(band["power_dbfs"] is None for band in result["bands"]))
