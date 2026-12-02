# Research basis

OpenSilence uses independent code and a public data format. The first experiments target one measurable question: how much discriminative information is in the sensor recording when the utterance, physical fit or speaker changes?

| Source | What it contributes | Boundary for OpenSilence |
| --- | --- | --- |
| [Wagner et al., Scientific Reports 2022](https://doi.org/10.1038/s41598-022-07842-9) and [corpus](https://www.vocaltractlab.de/index.php?page=birkholz-supplements) | Two radar paths, 100 sweeps/s, two people, three sessions per person and a 50-word corpus. | Participants vocalized the words. RF-only evaluation demonstrates sensing of articulation during voiced speech. The source data are not a silent wearable benchmark. |
| [Digehsara et al., Interspeech 2022](https://www.isca-archive.org/interspeech_2022/aminidigehsara22_interspeech.html) | Headset placement and cross-session variation. The [supplement page](https://www.vocaltractlab.de/index.php?page=birkholz-supplements) supplies printable fixture files. | Treat fit and reattachment as experimental variables. |
| [mSilent, ACM IMWUT 2023](https://doi.org/10.1145/3580838) | Research precedent for contactless mmWave silent recognition. | Different sensor geometry and task. OpenSilence has no verified import for this corpus. |
| [RVTALL paper](https://doi.org/10.1038/s41597-023-02793-w) and [CC0 collection](https://doi.org/10.6084/m9.figshare.c.6942846.v1) | UWB and mmWave recordings with video, landmarks and audio. | The primary paper describes participants pronouncing prompted speech. A silent subset needs independent provenance before it can support a silent benchmark. The processed archive alone is approximately 11.75 GB. |
| [Somach sEMG data](https://github.com/Somach-Systems-Inc/semg-silent-speech/blob/5ad28f5bdca7e56610285ae9302f1890df5560e6/data/README.md) | Small downloadable set with explicit mouthing labels and controls. | One participant, contact electrodes. Separate sensor modality and within-session result. |
| [Gaddy and Klein, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.445/) and [dataset](https://doi.org/10.5281/zenodo.4064409) | Paired facial EMG and prompted silent speech. | Useful for longer-text software experiments. Sensor weights trained here do not transfer directly to RF. |
| [Cornell SoniSpeech](https://doi.org/10.7298/xjjr-9m85) | 34 hours of ultrasound echo, audio and video, including silent takes and open-vocabulary baseline. | Acoustic sensing and CC BY-NC 4.0 data. Use within its terms. |
| [Tacit engineering write-up](https://www.tacit.ai/journal/chasing-silent-speech), [US device patent](https://patents.google.com/patent/US12198698B1/en), [US method patent](https://patents.google.com/patent/US12469488B2/en) | Public discussion of RF channel sensing, headset integration and cross-user generalization. | The project's MIT license covers OpenSilence contributions. Third-party patents, datasets and hardware designs have their own terms. These records do not provide a manufacturing specification for Tacit's product. |

## Headphone and contact sensors

| Source | Signal and data | Relevance to the Mac |
| --- | --- | --- |
| [Apple Core Motion](https://developer.apple.com/videos/play/wwdc2023/10179/) | Compatible spatial-audio devices expose acceleration, rotation rate and attitude. A binaural pair can switch which earbud reports motion. | Use the public motion API and verify the actual stream on each device. The API describes motion access. |
| [MuteIt, ACM IMWUT 2022](https://doi.org/10.1145/3550281) | Two IMUs mounted on an ear hook track jaw motion. The study used a 100-word evaluation and 20 participants. | Placement and a second spatial measurement are part of the tested system. |
| [QuietSync, ACM ICMI 2024](https://doi.org/10.1145/3678957.3685720) | A near-jaw IMU and dry contact electrodes reached 94.2% on 12 commands with nine participants. | Tests complementarity between rotation and muscle signals, with the sensor positions defined by the prototype. |
| [ReHEarSSE, ACM CHI 2024](https://doi.org/10.1145/3613904.3642095) | Ultrasound from an ANC earbud, with its inward-facing microphone wired out by the researchers. It scored 89.3% on 100 unseen words spelled letter by letter. | An exposed ear-canal audio path and a spelling protocol were part of the result. |
| [InvisiSpeech, ACM UIST 2026](https://siplab.org/projects/InvisiSpeech) | A tooth-coupled vibration sensor with a personalized decoder scored 91.54% seated, 86.27% in noise, and 47.63% walking across 50 commands and 15 people. | The sensor is mechanically coupled to a molar. An exploratory free-form check involved ten takes from one participant. |

For the hardware available to OpenSilence, collect the same silent takes from the camera and headset, including quiet rest, head turns and headset refitting. Compare the two inputs independently and together on held-out takes. See [the synchronization and evaluation procedure](fusion.md#headphone-motion-on-macos).

## Community implementations

| Project | What its source implements | Evaluation evidence |
| --- | --- | --- |
| [Oliver Hull's Silent Dictation](https://github.com/oliverbhull/silent-dictation) | AirPods motion templates learned from paired audible and silent takes, with explicit rest and head-motion controls. | Its evaluation compares both motion-only template models against identical fresh silent takes and controls from the user. |
| [Subvox](https://github.com/joeblau/subvox) | Core Motion, bounded DTW, acceleration, rotation and attitude channel selection. | Leave-one-out command retrieval and a label-permutation baseline. |
| [SilentLink](https://github.com/kohqingjia/silentlink) | Gap-aware processing and a session and day holdout for AirPods recordings. Separate camera practice uses an Auto-AVSR backend. | The source describes the split and recording protocol. It reports no measured headphone recognition performance. |
| [Hushkey](https://github.com/amirrsyed/hushkey) | Auto-AVSR with trainable LoRA and a kinematic branch that uses visible lip, jaw and throat movement. | The training guide includes an ablation for the kinematic input. The released architecture initializes the branch's contribution at zero. |
| [Mindreader](https://github.com/cambaughn/mindreader/blob/main/docs/report.md) and [Ke Wang's Silent Dictation engine](https://github.com/KeWang0622/silent-dictation) | FLARE uses aligned mouth and whole-face streams, with a personal fine-tuning path. | Mindreader reports 36.3% word error rate and six exact results on 28 held-out silent sentences after training on 113 silent takes from the same person. The FLARE checkpoint has its own non-commercial terms. |

## Road to continuous RF dictation

First show that a wearable fixture captures repeatable changes for silent articulation. Then measure predefined command recognition with no-motion and nuisance controls, keeping users and sessions separate as appropriate. Only then use a richer sentence corpus to compare CTC and other decoders under disjoint speakers and text. Compare sensor-only results against any language model or personalization before attributing gains to sensing. See [validation](validation.md).
