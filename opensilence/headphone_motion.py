"""Read an opt-in Core Motion stream and align bounded samples by host receipt."""

from collections import deque
from contextlib import contextmanager
import json
import math
from pathlib import Path
import subprocess
from threading import Lock, Thread
import time

import numpy as np


BRIDGE = Path("dist/headphone-motion/OpenSilenceMotion.app/Contents/MacOS/OpenSilenceMotion")
CHANNELS = ["rotation-x-rad-s", "rotation-y-rad-s", "rotation-z-rad-s",
            "acceleration-x-g", "acceleration-y-g", "acceleration-z-g"]


def uptime():
    # Foundation's systemUptime uses Darwin's awake-time clock.
    return time.clock_gettime(time.CLOCK_UPTIME_RAW)


def check(path):
    path = path.resolve()
    if not path.is_file():
        raise ValueError("Build the motion bridge with bash scripts/build-headphone-motion.sh")
    try:
        result = subprocess.run([str(path), "--check"], capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Headphone motion check timed out") from exc
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Headphone motion check failed")
    return json.loads(result.stdout)


class MotionStream:
    def __init__(self, process):
        self.process = process
        self.samples = deque(maxlen=3000)
        self.lock = Lock()
        self.reader = Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        previous = -math.inf
        for line in self.process.stdout:
            try:
                event = json.loads(line)
                timestamp, received, values = event["timestamp"], event["received"], event["values"]
                if (len(values) != len(CHANNELS) or not all(map(math.isfinite, [timestamp, received, *values]))
                        or timestamp <= previous):
                    continue
            except (ValueError, KeyError, TypeError):
                continue
            previous = timestamp
            with self.lock:
                self.samples.append((timestamp, received, values))

    def ready(self):
        if self.process.poll() is not None:
            raise ValueError("Headphone motion stopped. Check your connection and Motion & Fitness permission.")
        with self.lock:
            return bool(self.samples and 0 <= uptime() - self.samples[-1][1] < 1)

    def window(self, start, end):
        with self.lock:
            samples = [(timestamp, received, values) for timestamp, received, values in self.samples
                       if start <= received <= end]
        if len(samples) < 10:
            raise ValueError("Too few headphone motion samples during the camera take")
        device, received, values = zip(*samples, strict=True)
        gaps = np.diff(device)
        if (received[0] - start > 0.35 or end - received[-1] > 0.35
                or max(gaps) > 0.35 or max(np.diff(received)) > 0.35 or any(np.diff(received) <= 0)):
            raise ValueError("Headphone motion did not continuously cover the camera take")
        rate = (len(device) - 1) / (device[-1] - device[0])
        return np.asarray(received) - start, np.asarray(values, dtype=np.float32), rate

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join()
        self.process.stdout.close()


@contextmanager
def stream(path):
    status = check(path)
    if not status["available"]:
        raise ValueError("Connect and wear motion-capable headphones, then select them as Mac audio output")
    if status["authorization"] in {"denied", "restricted"}:
        raise ValueError("Allow OpenSilence Motion in Motion & Fitness settings")
    process = subprocess.Popen([str(path.resolve()), "--stream"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True)
    motion = MotionStream(process)
    try:
        yield motion
    finally:
        motion.close()
