import importlib.util
import json
import socket
import struct
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from opensilence.demo import generate_ctc_demo, generate_demo
from opensilence.dresden import parse_sweep
from opensilence.librevna import capture, sweeps
from opensilence.protocol import (
    Header, compare_sweeps, inspect_recording, read_recording, write_recording,
)
from opensilence.recognition import CommandModel, evaluate_commands, fit_commands, load_split, word_errors


def point(index, value=0.1, dbm=-10):
    return json.dumps({
        "pointNum": index,
        "frequency": 500_000_000.0 + index * 20_000_000.25,
        "dBm": dbm,
        "Z0": 50,
        "measurements": {"S21_real": value, "S21_imag": -0.01},
    }) + "\n"


class RecordingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def test_roundtrip_and_incomplete_take(self):
        path = self.work / "take.jsonl"
        header = Header("test", "features", ["ch"], [], "p01", "s01", "aç", "device")
        write_recording(path, header, [(0, [1]), (20_000_000, [2])])
        recording = read_recording(path)
        self.assertEqual(recording.header, header)
        self.assertEqual(inspect_recording(recording)["observed_rate_hz"], 50)
        with self.assertRaises(FileExistsError):
            write_recording(path, header, [(0, [7]), (10, [8])])
        self.assertEqual(read_recording(path).values.ravel().tolist(), [1, 2])
        path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "missing end record"):
            read_recording(path)

    def test_invalid_take_is_removed(self):
        path = self.work / "invalid.jsonl"
        header = Header("test", "features", ["ch"], [], "p01", "s01", "go", "device")
        with self.assertRaisesRegex(ValueError, "timestamps"):
            write_recording(path, header, [(0, [1]), (0, [2])])
        self.assertFalse(path.exists())

    def test_closed_vocabulary_and_group_leakage(self):
        generate_demo(self.work)
        train = load_split(self.work / "train")
        test = load_split(self.work / "test")
        result = evaluate_commands(train, test, "speaker")
        self.assertEqual((result["train"], result["test"]), (36, 24))
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["majority_accuracy"], 0.25)
        with self.assertRaisesRegex(ValueError, "speaker leakage"):
            evaluate_commands(train, train, "speaker")
        with self.assertRaisesRegex(ValueError, "session leakage"):
            evaluate_commands(train, train, "session")

    def test_command_model_roundtrip_and_unlabelled_prediction(self):
        generate_demo(self.work)
        model = fit_commands(load_split(self.work / "train"))
        sample = read_recording(self.work / "test" / "d-open-0.jsonl")
        unknown = replace(sample, header=replace(sample.header, prompt="unknown"))
        path = self.work / "commands.npz"
        model.save(path)
        loaded = CommandModel.load(path)
        self.assertEqual(loaded.predict(unknown), model.predict(sample))
        self.assertEqual(loaded.predict(unknown)["prediction"], "open")
        mismatch = replace(sample, header=replace(sample.header, source="other"))
        with self.assertRaisesRegex(ValueError, "capture layout"):
            loaded.predict(mismatch)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CTC extra required")
    def test_ctc_checkpoint_decoding_and_holdouts(self):
        import torch
        from opensilence import ctc

        torch.set_num_threads(2)
        generate_ctc_demo(self.work)
        train = load_split(self.work / "train")
        test = load_split(self.work / "test")
        checkpoint = self.work / "model.pt"
        loss = ctc.fit(train, checkpoint, epochs=12, seed=42, batch_size=16)["epoch_loss"]
        self.assertLess(loss[-1], loss[0])
        result = ctc.evaluate(checkpoint, test, "speaker", require_unseen_text=True)
        self.assertEqual((result["test"], result["unseen_references"]), (40, 40))
        self.assertGreater(result["reference_words"], 0)
        with self.assertRaisesRegex(ValueError, "speaker leakage"):
            ctc.evaluate(checkpoint, train, "speaker")
        with self.assertRaisesRegex(ValueError, "reference transcript"):
            ctc.evaluate(checkpoint, train, "speaker", require_unseen_text=True)
        self.assertEqual(ctc.decode([1, 1, 0, 1, 2], ["a", "b"]), "aab")

    def test_tcp_capture(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            port = server.getsockname()[1]

            def send():
                connection, _ = server.accept()
                with connection:
                    try:
                        connection.sendall(point(1).encode())
                        for _ in range(50):
                            connection.sendall((point(0) + point(1, 0.2)).encode())
                            time.sleep(0.004)
                    except (BrokenPipeError, ConnectionResetError):
                        pass

            thread = threading.Thread(target=send, daemon=True)
            thread.start()
            path = self.work / "capture.jsonl"
            capture(path, host="127.0.0.1", port=port, points=2, channels=["S21"],
                    duration=0.025, speaker="p", session="s", prompt="control",
                    timeout=2, articulation="control")
            thread.join(timeout=2)
        recording = read_recording(path)
        self.assertEqual(recording.header.frequencies_hz, [500_000_000, 520_000_000])
        self.assertEqual(recording.header.source_power_dbm, -10)
        np.testing.assert_allclose(recording.values[0], [0.1, -0.01, 0.2, -0.01])

    def test_changed_sweep_settings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "source level"):
            list(sweeps([point(0), point(1, dbm=-20)], 2, ["S21"]))

    def test_bench_comparison_preserves_static_change(self):
        paths = [self.work / filename for filename in ("rest.jsonl", "moved.jsonl")]
        header = Header("test", "sweep-iq", ["S21"], [500_000_000], "fixture", "s01",
                        "test", "device", articulation="control")
        for path, value in zip(paths, [0.1, 0.2], strict=True):
            write_recording(path, header, [(0, [value, 0]), (10, [value, 0])])
        result, = compare_sweeps(*(read_recording(path) for path in paths))
        self.assertAlmostEqual(result["median_shift_db"], 6.0206, places=4)
        self.assertEqual(result["reference_mad_db"], 0)

    def test_binary_dresden_channel_order(self):
        header = struct.pack("<I", 0) + bytes([2, 8, 2])
        header += struct.pack("<4I", 2, 2, 10, 11)
        header += struct.pack("<8i", 500_000, 600_000, 0, 0, 0, 0, 0, 0)
        header += struct.pack("<2H", 0, 1)
        points = np.arange(2 * 256 * 2 * 2, dtype="<f4").reshape(2, 256, 2, 2)
        frequencies, values = parse_sweep(header + points.tobytes())
        self.assertEqual(frequencies, [500_000_000, 600_000_000])
        np.testing.assert_array_equal(values[0], [2, 3, 0, 1, 6, 7, 4, 5])

    def test_corpus_word_error_counts(self):
        self.assertEqual(word_errors("A  B C", "a D c extra"), (2, 3))
        self.assertEqual(word_errors("iki   üç", ""), (2, 2))


if __name__ == "__main__":
    unittest.main()
