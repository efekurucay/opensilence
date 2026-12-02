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

## Road to continuous RF dictation

First show that a wearable fixture captures repeatable changes for silent articulation. Then measure predefined command recognition with no-motion and nuisance controls, keeping users and sessions separate as appropriate. Only then use a richer sentence corpus to compare CTC and other decoders under disjoint speakers and text. Compare sensor-only results against any language model or personalization before attributing gains to sensing. See [validation](validation.md).
