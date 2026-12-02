"""Measure CTC-head adaptation on true-silent video with a frozen visual encoder."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import sentencepiece
import torch
from torch.nn import functional as F

from opensilence.recognition import word_errors
from opensilence.visual import VisualReader, file_frames
from scripts.benchmark_commands import ASSET_05, ASSET_06, load
from scripts.benchmark_fusion import ARCHIVES, BASE, RUNTIME
from scripts.benchmark_visual import DatasetArchive, normalize

ROOT = Path("runs/visual-adapt")
TRAIN_SESSIONS = [
    (session, asset)
    for asset, sessions in (
        (ARCHIVES["silent_eval"],
         ("005", "015", "026", "030", "048", "049", "068", "075", "076", "088", "135", "136", "148")),
        (ASSET_05, ("007", "016", "024", "043", "052", "054", "060")),
    )
    for session in sessions
]
DEVELOPMENT = "001"
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/mpc001/auto_avsr/"
    "182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model"
)
TOKENIZER_SHA256 = "2c1d648ccf5fdce6612ecbea2ffbd1cab5aabc90458781186175c3911c4bdb1e"


def tokenizer():
    model = RUNTIME / "engine/models/vsr/unigram5000.model"
    if model.is_file():
        content = model.read_bytes()
    else:
        with urlopen(TOKENIZER_URL, timeout=30) as response:
            content = response.read(1_000_000)
    if hashlib.sha256(content).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("unexpected tokenizer hash")
    if not model.is_file():
        model.write_bytes(content)
    return sentencepiece.SentencePieceProcessor(model_file=str(model))


def fetch_session(root, name, location):
    asset, size = location
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    missing = [file for file in ("transcript.json", "video.mp4") if not (folder / file).is_file()]
    if missing:
        with ZipFile(DatasetArchive(f"{BASE}{asset}/content", size)) as archive:
            for file in missing:
                (folder / file).write_bytes(archive.read(f"{name}/{file}"))
    return folder, json.loads((folder / "transcript.json").read_text())


def features(reader, folder, prompts, limit):
    cache = ROOT / f"{folder.parent.name}-{folder.name}.npz"
    ids = sorted(prompts)[:limit]
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as stored:
            values = [stored[key] for key in ids]
    else:
        values = []
        for key in ids:
            prompt = prompts[key]
            video = file_frames(reader.cv, folder / "video.mp4", prompt["start"],
                                prompt["end"] - prompt["start"])
            rois, _, _ = reader.prepare(video)
            values.append(reader.reader.encode(rois).numpy())
        np.savez_compressed(cache, **dict(zip(ids, values, strict=True)))
        print(f"Encoded {folder.parent.name}/{folder.name}: {len(values)} clips", file=sys.stderr,
              flush=True)
    return [(torch.from_numpy(value), normalize(prompts[key]["transcript"]))
            for key, value in zip(ids, values, strict=True)]


def score(decode, samples):
    errors = words = exact = 0
    for encoding, expected in samples:
        edits, count = word_errors(expected, normalize(decode(encoding)))
        errors += edits
        words += count
        exact += edits == 0
    return {"word_edits": errors, "reference_words": words, "wer": errors / words,
            "exact": exact, "clips": len(samples)}


def set_ctc_weight(reader, weight):
    reader.beam.weights.update(ctc=weight, decoder=1 - weight)


def best_ctc_weight(reader, development):
    candidates = []
    for weight in (0.1, 0.35, 0.65):
        set_ctc_weight(reader, weight)
        candidates.append((score(reader.beam_search, development)["word_edits"], weight))
    _, weight = min(candidates)
    set_ctc_weight(reader, weight)
    return weight


def fit_head(reader, train, development):
    subwords = tokenizer()
    lookup = {token: index for index, token in enumerate(reader.token_list)}
    targets = [
        torch.tensor([lookup.get(piece, lookup["<unk>"])
                      for piece in subwords.encode(" ".join(text.upper().split()), out_type=str)])
        for _, text in train
    ]
    head = reader.model.ctc.ctc_lo
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0004)
    best = None
    for epoch in range(1, 13):
        order = torch.randperm(len(train)).tolist()
        for start in range(0, len(order), 8):
            batch = order[start:start + 8]
            inputs = [train[i][0] for i in batch]
            labels = [targets[i] for i in batch]
            logits = head(torch.nn.utils.rnn.pad_sequence(inputs))
            optimizer.zero_grad()
            loss = F.ctc_loss(logits.log_softmax(-1), torch.cat(labels),
                              torch.tensor([len(x) for x in inputs]),
                              torch.tensor([len(y) for y in labels]), zero_infinity=True)
            loss.backward()
            optimizer.step()
        errors = score(reader.greedy, development)["word_edits"]
        if best is None or errors < best[0]:
            best = errors, epoch, {key: value.detach().clone() for key, value in head.state_dict().items()}
    head.load_state_dict(best[2])
    return best[1]


def evaluate(budget, test_session, export_head=None):
    torch.manual_seed(12)
    visual = VisualReader(RUNTIME, beam=12)
    reader = visual.reader
    sessions = TRAIN_SESSIONS[:budget // 40]
    train = [
        sample for session, asset in sessions
        for sample in features(visual, *fetch_session(ROOT, f"SoniSpeech_silent_train/session_{session}", asset),
                               limit=40)
    ]
    development = features(visual, *load(DEVELOPMENT, "silent_eval"), limit=20)
    test_data = (fetch_session(RUNTIME / "samples", "SoniSpeech_silent_eval/session_018", ASSET_06)
                 if test_session == "018" else load(test_session, "silent_eval"))
    test = features(visual, *test_data, limit=20)
    train_phrases = {" ".join(text.split()) for _, text in train}
    if train_phrases.intersection(" ".join(text.split()) for _, text in development + test):
        raise ValueError("training and evaluation have an identical prompt")

    baseline = score(reader.beam_search, test)
    frozen_weight = best_ctc_weight(reader, development)
    tuned_frozen = score(reader.beam_search, test)
    epoch = fit_head(reader, train, development)
    weight = best_ctc_weight(reader, development)
    adapted = score(reader.beam_search, test)
    if export_head is not None:
        head = reader.model.ctc.ctc_lo
        parameters = {name: value.detach().cpu().numpy() for name, value in head.state_dict().items()}
        with export_head.open("xb") as stream:
            np.savez_compressed(stream, ctc_weight=weight, **parameters)
    return {
        "dataset": "SoniSpeech",
        "input": "video-only",
        "scope": "one participant, silent training and test utterances with disjoint prompts",
        "train_sessions": [session for session, _ in sessions],
        "train_clips": len(train),
        "development_session": DEVELOPMENT,
        "test_session": test_session,
        "epoch": epoch,
        "ctc_weight": weight,
        "baseline": baseline,
        "tuned_frozen": {"ctc_weight": frozen_weight, **tuned_frozen},
        "adapted": adapted,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-budget", type=int, choices=(160, 400, 800), default=400)
    parser.add_argument("--test-session", choices=("013", "016", "018"), default="016")
    parser.add_argument("--export-head", type=Path)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    print(json.dumps(evaluate(args.training_budget, args.test_session, args.export_head), indent=2))


if __name__ == "__main__":
    main()
