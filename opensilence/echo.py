"""Low-amplitude chirp generation and matched-filter features for the audio bench."""

import numpy as np

RATE = 48_000
STEP = RATE // 25
TONES = (12_000, 14_000, 16_000, 17_000, 18_000, 19_000, 20_000, 21_000)
TONE_SLOT = 16_800
TONE_LENGTH = 9_600
CARRIERS = (18_000, 20_000, 21_000)
CARRIER_OFFSETS = (-150, -100, 100, 150)
CARRIER_GUARD = 5


def tone_stimulus():
    each = np.arange(TONE_LENGTH) / RATE
    ramp = np.hanning(960)
    window = np.ones(TONE_LENGTH)
    window[:480], window[-480:] = ramp[:480], ramp[-480:]
    output = np.zeros((len(TONES), TONE_SLOT), dtype=np.float32)
    for index, frequency in enumerate(TONES):
        output[index, 2400:2400 + TONE_LENGTH] = 0.012 * window * np.sin(2 * np.pi * frequency * each)
    return output.ravel()


def tone_levels(samples):
    samples = np.asarray(samples)
    if samples.shape != (len(TONES) * TONE_SLOT,) or not np.isfinite(samples).all():
        raise ValueError("expected a complete finite mono tone check")
    size = 4096
    window = np.hanning(size)
    time = np.arange(size) / RATE

    def amplitude(start, frequency):
        oscillator = window * np.exp(-2j * np.pi * frequency * time)
        return abs(np.dot(samples[start:start + size], oscillator))

    results = []
    for index, frequency in enumerate(TONES):
        start = index * TONE_SLOT
        on = amplitude(start + 5600, frequency)
        floor = [amplitude(start + 5600, frequency + offset) for offset in (-120, -60, 60, 120)]
        floor.extend([amplitude(max(0, start - 3200), frequency),
                      amplitude(start + 12500, frequency)])
        contrast = 20 * np.log10(max(on, 1e-9) / max(float(np.median(floor)), 1e-9))
        results.append({"hz": frequency, "contrast_db": round(float(contrast), 2),
                        "amplitude": round(float(2 * on / window.sum()), 8)})
    return results


def carrier_stimulus(seconds):
    time = np.arange(STEP * int(np.ceil(seconds * RATE / STEP))) / RATE
    edge = np.minimum(np.minimum(time * 50, (time[-1] - time) * 50), 1)
    waveform = sum(0.004 * np.sin(2 * np.pi * frequency * time) for frequency in CARRIERS)
    return (waveform * edge).astype(np.float32)


def carrier_features(samples):
    samples = np.asarray(samples)
    if samples.ndim != 1 or len(samples) < STEP * (2 * CARRIER_GUARD + 12) or not np.isfinite(samples).all():
        raise ValueError("record a finite mono carrier take of at least one second")
    blocks = samples[:len(samples) // STEP * STEP].reshape(-1, STEP)
    blocks = blocks[CARRIER_GUARD:-CARRIER_GUARD]
    time = np.arange(STEP) / RATE
    window = np.hanning(STEP)
    features = []
    quality = []
    for frequency in CARRIERS:
        bins = frequency + np.array([0, *CARRIER_OFFSETS])
        reference = window * np.exp(-2j * np.pi * bins[:, None] * time)
        response = blocks @ reference.T
        signal = response[:, 0]
        magnitude = 20 * np.log10(np.maximum(abs(signal), 1e-12))
        phase = np.unwrap(np.angle(signal))
        contrast = 20 * np.log10(max(float(np.median(abs(signal))), 1e-12)
                                 / max(float(np.median(abs(response[:, 1:]))), 1e-12))
        quality.append({
            "hz": frequency, "contrast_db": round(float(contrast), 3),
            "amplitude_iqr_db": round(float(np.percentile(magnitude, 75)
                                           - np.percentile(magnitude, 25)), 3),
            "phase_step_p95_rad": round(float(np.percentile(abs(np.diff(phase)), 95)), 3),
        })
        features.extend([magnitude - magnitude[0], phase - phase[0]])
    if min(row["contrast_db"] for row in quality) < 12:
        raise ValueError("weak carrier return; at least one carrier had less than 12 dB contrast")
    return np.stack(features, axis=1).astype(np.float32), quality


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
