"""Measure which parts of the HPSpeech band are present in a local WAV recording."""

import wave

import numpy as np

BAND_EDGES_HZ = (20_000, 21_000, 22_000, 23_000, 24_000)
WINDOW_SAMPLES = 4096


def inspect_wav(path, channel=0):
    """Estimate acoustic-band power without opening an audio device."""
    with wave.open(str(path), "rb") as audio:
        rate = audio.getframerate()
        count = audio.getnframes()
        channels = audio.getnchannels()
        if audio.getsampwidth() != 2:
            raise ValueError("expected a 16-bit PCM WAV")
        if not 0 <= channel < channels:
            raise ValueError(f"channel must be between 0 and {channels - 1}")
        if count == 0:
            raise ValueError("the WAV contains no samples")

        size = min(WINDOW_SAMPLES, count)
        window = np.hanning(size) if size > 2 else np.ones(size)
        frequencies = np.fft.rfftfreq(size, d=1 / rate)
        spectrum = np.zeros_like(frequencies)
        clipped = windows = samples_read = 0
        while raw := audio.readframes(size):
            samples = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)[:, channel]
            samples_read += len(samples)
            clipped += int(np.count_nonzero((samples == -32768) | (samples == 32767)))
            if len(samples) == size:
                signal = samples.astype(np.float64) / 32768
                spectrum += np.abs(np.fft.rfft(signal * window)) ** 2
                windows += 1
        if samples_read != count or not windows:
            raise ValueError("the WAV ended before its declared sample count")

    spectrum *= 2 / (windows * size * np.sum(window ** 2))
    spectrum[0] /= 2
    if size % 2 == 0:
        spectrum[-1] /= 2

    bands = []
    for lower, upper in zip(BAND_EDGES_HZ, BAND_EDGES_HZ[1:]):
        available = upper <= rate / 2
        power = float(spectrum[(frequencies >= lower) & (frequencies < upper)].sum())
        bands.append({
            "low_hz": lower,
            "high_hz": upper,
            "covered_by_sample_rate": available,
            "power_dbfs": float(10 * np.log10(power)) if available and power > 0 else None,
        })
    return {
        "sample_rate_hz": rate,
        "nyquist_hz": rate / 2,
        "channels": channels,
        "selected_channel": channel,
        "duration_s": count / rate,
        "clipped_samples": clipped,
        "averaged_windows": windows,
        "bands": bands,
    }
