# Can I use headphones I already own?

OpenSilence can collect motion from headphones that expose Apple Core Motion on macOS. This route reads acceleration and rotation alongside the Mac camera. It needs a compatible headset and Motion & Fitness permission. See the [headphone motion instructions](fusion.md#headphone-motion-on-macos).

OpenSilence's RF experiment needs a controlled RF source and a receiver that exposes coherent measurements such as S21. A standard Bluetooth audio connection exposes audio streams. A spare over-ear enclosure can serve as a mechanical fixture for dedicated sensors. [Bluetooth Hands-Free Profile](https://www.bluetooth.com/specifications/specs/hands-free-profile-1-10/) · [OpenSilence RF bench](hardware.md)

## Acoustic experiment with existing headphones

Cornell's [HPSpeech](https://czhang.org/assets/pdf/HPSpeech.pdf) sent a 20–24 kHz sweep through headphone drivers and measured changes in the echoes near the jaw joint. In its Bose QC45 and Adesso Xtream G1 setups, the researchers added inward-facing miniature microphones and connected them and the built-in headphone drivers to a Teensy 4.1. They reported over 90% accuracy for eight predefined commands with person-specific models and somewhat exaggerated articulation. The researchers could not access the Bose internal microphone through an API. Reuse of a specific internal microphone depends on the firmware and the audio route.

| What you have | First measurement |
| --- | --- |
| Wired over-ear headphones and an independent microphone/audio interface | Use the headphone as the output and fixture. Check whether the external microphone, interface and playback path preserve the band. A common sample clock for TX and RX simplifies later echo measurement. |
| Consumer Bluetooth headset | Identify the actual input route and channel. A typical 8 or 16 kHz call recording cannot represent the 20–24 kHz band. A 48 kHz export may be upsampled and still contain no energy there. |
| An open sensing earphone platform | [OpenEarable 2.0](https://github.com/OpenEarable/open-earable-2) provides internal microphones and access to sensor data. Verify the actual firmware recording path, channel access and bandwidth for the planned experiment. |

[Microsoft's documentation of Bluetooth call audio sample rates](https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/bluetooth-classic-audio) · [OpenEarable 2.0 paper](https://publikationen.bibliothek.kit.edu/en/1000180676)

## Verify a recording path

1. With the headphones off the head and fixed in a bench fixture, record two takes from the **same input route** at the same gain. Record one quiet control. For the other, use an existing known test stimulus at low level and record it from the intended microphone. Avoid increasing playback gain to compensate for a recording route that filters the target band.
2. Export each take as 16-bit PCM WAV at the actual capture rate. Use 48 kHz or higher for the 20–24 kHz check. Leave sample-rate conversion and automatic gain disabled when the recorder supports it.
3. Run the analyser on both takes. For stereo files, use `--channel 0` or `--channel 1` to inspect each input separately.

```sh
uv run opensilence acoustic-probe quiet.wav
uv run opensilence acoustic-probe stimulus.wav
```

The report includes the sample rate, Nyquist limit, clipped sample count and mean recorded power in each 1 kHz band from 20 to 24 kHz. A repeatable increase over the quiet control is evidence the selected output and input can carry energy in that band. It does not measure SPL, identify which physical microphone the operating system selected, measure echoes, or establish silent speech accuracy.

## After the bandwidth check

Use separate stationary and controlled-motion recordings with repeat fixture placements. A synchronized stimulus and recorder allow alignment of successive sweeps and construction of time-by-delay echo features. Compare those features against cable motion and quiet controls before collecting speech. OpenSilence has not run this experiment on a physical consumer headset.
