import tempfile
import unittest
from pathlib import Path

import numpy as np

from opensilence.echo import (
    RATE, TONES, carrier_features, carrier_stimulus, echo_features, stimulus, tone_levels,
    tone_stimulus,
)
from opensilence.fusion import FusionModel, evaluate_fusion, fit_fusion, pairs
from opensilence.protocol import Header, Recording, write_recording


class FusionTest(unittest.TestCase):
    def recordings(self, session):
        records = []
        times = np.arange(6, dtype=np.int64) * 40_000_000
        shape = np.array([0, 1, 0, -1, 0, 0], dtype=np.float32)
        for index in range(4):
            modalities = []
            for source, position in (("camera", 0), ("echo", 1)):
                polarity = 1 if index & (1 << position) else -1
                header = Header(source, "features", ["feature"], [], "speaker", session,
                                str(index), "synthetic", articulation="synthetic")
                modalities.append(Recording(header, times, (shape * polarity)[:, None]))
            records.append(tuple(modalities))
        return records

    def test_complementary_sensors_and_camera_fallback(self):
        train, test = self.recordings("first"), self.recordings("second")
        report = evaluate_fusion(train, test, "session")
        self.assertEqual(report["accuracy"], {"video": .5, "sensor": .5, "fusion": 1})
        with tempfile.TemporaryDirectory() as directory:
            model = fit_fusion(train)
            path = Path(directory) / "model"
            model.save(path)
            restored = FusionModel.load(path)
            camera, echo = test[3]
            self.assertEqual(restored.predict(camera, echo)["prediction"], "3")
            self.assertIsNone(restored.predict(camera)["sensor"])
            with self.assertRaisesRegex(ValueError, "does not match"):
                restored.predict(camera, test[0][1])
        with self.assertRaisesRegex(ValueError, "session leakage"):
            evaluate_fusion(train, train, "session")
        with self.assertRaisesRegex(ValueError, "session leakage"):
            evaluate_fusion(train, test, "session", validation=test)

    def test_calibration_can_discard_a_misleading_sensor(self):
        from dataclasses import replace

        train = self.recordings("train")
        validation = [
            (camera, replace(sensor, values=-sensor.values))
            for camera, sensor in self.recordings("validation")
        ]
        report = evaluate_fusion(train, self.recordings("test"), "session", validation)
        self.assertEqual(report["sensor_weight"], 0)

    def test_pairs_require_both_modalities(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = self.recordings("a")[0][0]
            folder = root / "video"
            folder.mkdir()
            write_recording(folder / "take.jsonl", recording.header,
                            zip(recording.timestamps_ns.tolist(), recording.values, strict=True))
            with self.assertRaisesRegex(ValueError, "matching"):
                pairs(root)


class EchoTest(unittest.TestCase):
    def test_carrier_features_detect_phase_changes_and_reject_mute(self):
        source = carrier_stimulus(2)
        time = np.arange(len(source)) / RATE
        phase = np.clip((time - .8) / .4, 0, 1) * .6
        source += .004 * (np.sin(2 * np.pi * 20_000 * time + phase)
                          - np.sin(2 * np.pi * 20_000 * time))
        features, quality = carrier_features(source)
        self.assertEqual([row["hz"] for row in quality], [18_000, 20_000, 21_000])
        self.assertAlmostEqual(float(features[-1, 3]), .6, places=3)
        self.assertAlmostEqual(float(features[-1, 1]), 0, places=3)
        with self.assertRaisesRegex(ValueError, "weak carrier"):
            carrier_features(np.zeros_like(source))

    def test_tone_strength_distinguishes_transmission_from_mute(self):
        transmitted = tone_stimulus()
        return_path = np.pad(transmitted * .01, (512, 0))[:len(transmitted)]
        tones = tone_levels(return_path)
        self.assertEqual([row["hz"] for row in tones], list(TONES))
        self.assertTrue(all(row["contrast_db"] > 20 for row in tones))
        self.assertTrue(all(row["amplitude"] == 0 for row in tone_levels(np.zeros_like(transmitted))))

    def test_return_survives_delay_and_rejects_unrelated_microphone_audio(self):
        source = stimulus(1.5)
        noise = np.random.default_rng(9).normal(0, .0001, len(source))
        delayed = np.pad(source, (273, 0))[:len(source)]
        reflected = np.pad(source, (325, 0))[:len(source)] * .35
        features, correlation, contrast = echo_features(delayed + reflected + noise)
        self.assertEqual(features.shape[1], 21)
        self.assertGreater(correlation, .5)
        self.assertGreater(contrast, 20)
        with self.assertRaisesRegex(ValueError, "weak probe return"):
            echo_features(noise)
