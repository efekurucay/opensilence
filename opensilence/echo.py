"""Low-amplitude chirp generation and matched-filter features for the audio bench."""

import numpy as np

RATE = 48_000
STEP = RATE // 25


def chirp(low_hz=18_000):
    time = np.arange(288) / RATE
    span = 3_000 / (len(time) / RATE)
    phase = 2 * np.pi * (low_hz * time + 0.5 * span * time ** 2)
    return np.hanning(len(time)) * np.exp(1j * phase)


def stimulus(seconds, low_hz=18_000):
    pulse = chirp(low_hz)
    period = np.zeros(STEP)
    period[:len(pulse)] = 0.02 * pulse.real
    return np.tile(period, int(np.ceil(seconds * RATE / STEP))).astype(np.float32)


def echo_features(samples, low_hz=18_000):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or len(samples) < STEP * 12 or not np.isfinite(samples).all():
        raise ValueError("record a finite mono audio segment longer than half a second")
    frequencies = np.fft.rfftfreq(len(samples), 1 / RATE)
    bins = np.fft.rfft(samples)
    bins[(frequencies < low_hz - 500) | (frequencies > low_hz + 3500)] = 0
    samples = np.fft.irfft(bins, n=len(samples))
    pulse = chirp(low_hz)
    search = np.correlate(samples[:STEP * 4], pulse, mode="valid")
    phase = int(np.argmax(np.abs(search))) % STEP
    origin = (phase - 32) % STEP
    response, quality, noise = [], [], []
    norm = np.linalg.norm(pulse)
    for start in range(origin, len(samples) - STEP, STEP):
        segment = samples[start:start + len(pulse) + 160]
        correlation = np.abs(np.correlate(segment, pulse, mode="valid"))
        window = segment[32:32 + len(pulse)]
        quality.append(correlation[32] / max(norm * np.linalg.norm(window), 1e-12))
        quiet = samples[start + STEP // 2:start + STEP // 2 + len(pulse)]
        noise.append(abs(np.vdot(pulse, quiet)))
        response.append(correlation[::8])
    median_quality = float(np.median(quality))
    contrast = float(20 * np.log10(max(np.median(np.asarray(response)[:, 4]), 1e-12)
                                    / max(np.median(noise), 1e-12)))
    if median_quality < 0.25 or contrast < 6:
        raise ValueError(f"weak probe return (match {median_quality:.2f}, contrast {contrast:.1f} dB)")
    return np.asarray(response, dtype=np.float32), median_quality, contrast
