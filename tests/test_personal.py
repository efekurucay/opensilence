import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from opensilence.personal import (
    STEPS, PersonalCommands, banded_trajectory_distances, calibrate_examples, predict_views, save_example,
    trajectory,
)
from opensilence.visual import InsufficientVideo


class PersonalCommandsTest(unittest.TestCase):
    def test_time_normalization_interpolates_and_normalizes(self):
        features = trajectory(np.array([[4, 0], [0, 3]], dtype=np.float32))
        self.assertEqual(features.shape, (STEPS, 2))
        np.testing.assert_allclose(features[[0, -1]], [[1, 0], [0, 1]])
        np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)

    def test_examples_round_trip_with_unicode_and_distinct_runner_up(self):
        first = trajectory(np.array([[1, 0]]))
        second = trajectory(np.array([[0, 1]]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_example(root, "ışığı aç", first)
            save_example(root, "ışığı aç", first)
            save_example(root, "kapat", second)
            model = PersonalCommands.load(root)
            result = model.predict(first)
            self.assertTrue(json.loads(json.dumps(result))["accepted"])
            self.assertEqual(result["text"], "ışığı aç")
            self.assertAlmostEqual(result["margin"], 1)
            self.assertEqual(len(list(root.iterdir())), 3)

    def test_out_of_set_and_ambiguous_samples_can_be_rejected(self):
        first = trajectory(np.array([[1, 0, 0]]))
        second = trajectory(np.array([[0, 1, 0]]))
        model = PersonalCommands([("open", first), ("close", second)])
        off_target = trajectory(np.array([[0.2, 0, 1]]))
        self.assertFalse(model.predict(off_target, maximum_distance=0.5)["accepted"])
        tied = trajectory(np.array([[1, 1, 0]]))
        self.assertEqual(model.predict(tied)["text"], "")

    def test_rejects_one_command_and_incompatible_shapes(self):
        good = trajectory(np.array([[1, 0]]))
        with self.assertRaisesRegex(ValueError, "at least two"):
            PersonalCommands([("one", good)])
        with self.assertRaisesRegex(ValueError, "matching"):
            PersonalCommands([("one", good), ("two", good[:, :1])])

    def test_paired_examples_combine_ambiguities_and_fall_back_to_visible_view(self):
        x = trajectory(np.array([[1, 0]]))
        y = trajectory(np.array([[0, 1]]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_example(root, "A", x, side=x)
            save_example(root, "B", x, side=y)
            save_example(root, "C", y, side=x)
            front = PersonalCommands.load(root)
            side = PersonalCommands.load(root, "side")
            self.assertFalse(front.predict(x)["accepted"])
            self.assertFalse(side.predict(x)["accepted"])
            self.assertEqual(predict_views(front, side, x, x, .5, 0, 2)["text"], "A")
            prediction = predict_views(front, side, None, y, .5, 0, 2)
            self.assertEqual(prediction["text"], "B")
            self.assertEqual(prediction["views"], ["side"])
            with self.assertRaises(InsufficientVideo):
                predict_views(front, side, None, None, .5, 0, 2)

    def test_calibration_uses_fresh_known_and_unrelated_takes(self):
        with tempfile.TemporaryDirectory() as directory:
            train, known, unrelated = [Path(directory) / name for name in ("train", "known", "other")]
            for label, vector in (("open", [1, 0, 0]), ("close", [0, 1, 0])):
                save_example(train, label, trajectory(np.array([vector])))
                save_example(known, label, trajectory(np.array([vector]) + [.01, .01, .1]))
            save_example(unrelated, "control", trajectory(np.array([[.1, 0, 1]])))
            result = calibrate_examples(train, known, unrelated)
            self.assertEqual(result["registered_correct_and_accepted"], 2)
            self.assertEqual(result["unregistered_accepted"], 0)
            with self.assertRaisesRegex(ValueError, "different"):
                calibrate_examples(train, train, unrelated)

    def test_timing_tolerance_recovers_a_shifted_pattern(self):
        pattern = np.eye(STEPS, dtype=np.float32)
        off_target = np.roll(pattern, -2, axis=1)
        query = np.roll(pattern, 4, axis=0)
        model = PersonalCommands([("right", pattern), ("other", off_target)])
        self.assertEqual(model.predict(query)["text"], "")
        off_target = np.roll(pattern, 8, axis=1)
        model = PersonalCommands([("right", pattern), ("other", off_target)])
        self.assertEqual(model.predict(query)["text"], "right")
        np.testing.assert_array_equal(model.distances(query, tolerance=0), [1, 1])

    def test_elastic_matching_stays_within_band_and_handles_local_tempo(self):
        template = np.eye(STEPS, dtype=np.float32)
        other = np.roll(template, 10, axis=1)
        indices = np.clip(np.rint(np.linspace(0, 1, STEPS) ** 1.5 * (STEPS - 1)).astype(int), 0, STEPS - 1)
        query = template[indices]
        scores = banded_trajectory_distances(np.stack([template, other]), query, 7)
        self.assertLess(scores[0], scores[1])
        self.assertLess(scores[0], 1 - (template * query).sum(axis=1).mean())
        model = PersonalCommands([("right", template), ("other", other)], matcher="dtw")
        self.assertEqual(model.predict(query)["text"], "right")
        np.testing.assert_allclose(banded_trajectory_distances(np.stack([template]), template, 0), [0])
