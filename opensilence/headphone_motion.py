"""Read an opt-in Core Motion stream and map its sample clock to the camera clock."""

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
MAX_GAP = 0.35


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
        previous_location = None
        for line in self.process.stdout:
            try:
                event = json.loads(line)
                timestamp, received, values = event["timestamp"], event["received"], event["values"]
                location = event.get("location")
                if (len(values) != len(CHANNELS) or not all(map(math.isfinite, [timestamp, received, *values]))
                        or location not in (None, "left", "right")):
                    continue
            except (ValueError, KeyError, TypeError):
                continue
            changed = previous_location and location and previous_location != location
            if timestamp <= previous and not changed:
                continue
            previous = timestamp
            previous_location = location or previous_location
            with self.lock:
                self.samples.append((timestamp, received, values, location))

    def ready(self):
        if self.process.poll() is not None:
            raise ValueError("Headphone motion stopped. Check your connection and Motion & Fitness permission.")
        with self.lock:
            return bool(self.samples and 0 <= uptime() - self.samples[-1][1] < 1)

    def window(self, start, end):
        with self.lock:
            nearby = [sample for sample in self.samples if start - MAX_GAP <= sample[1] <= end + MAX_GAP]
        if len(nearby) < 10:
            raise ValueError("Too few headphone motion samples during the camera take")
        device, received, values, locations = zip(*nearby, strict=True)
        device, received = np.asarray(device), np.asarray(received)
        sources = {source for stamp, source in zip(received, locations, strict=True)
                   if start <= stamp <= end and source}
        if len(sources) > 1:
            raise ValueError("The headphone motion source changed ears during the take. Try again.")
        # Preserve the sensor intervals even when Bluetooth delivers callbacks unevenly.
        core = (received >= start) & (received <= end)
        if not core.any():
            raise ValueError("Too few headphone motion samples during the camera take")
        mapped = device + np.median(received[core] - device[core]) - start
        mask = (mapped >= -1e-9) & (mapped <= end - start + 1e-9)
        if sources:
            source = sources.pop()
            mask &= np.array([location in (None, source) for location in locations])
        if np.count_nonzero(mask) < 10:
            raise ValueError("Too few headphone motion samples during the camera take")
        device, received, mapped = device[mask], received[mask], np.clip(mapped[mask], 0, end - start)
        gaps = np.diff(device)
        arrivals = np.diff(received)
        if (mapped[0] > MAX_GAP or end - start - mapped[-1] > MAX_GAP
                or gaps.max() > MAX_GAP or arrivals.max() > MAX_GAP or (arrivals <= 0).any()):
            raise ValueError("Headphone motion did not continuously cover the camera take")
        rate = (len(device) - 1) / (device[-1] - device[0])
        return mapped, np.asarray(values, dtype=np.float32)[mask], rate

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
