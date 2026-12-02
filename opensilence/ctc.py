"""Train and evaluate a CPU character-CTC sequence recognizer."""

import json

import numpy as np
import torch
from torch import nn

from .recognition import frame_features, group, normalize_text, word_errors


def network(width):
    return nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), Encoder())


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(64, 64, batch_first=True)

    def forward(self, inputs):
        output, _ = self.recurrent(inputs)
        return output


def model_for(width, vocabulary_size):
    return nn.Sequential(network(width), nn.Linear(64, vocabulary_size))


def decode(tokens, alphabet):
    output = []
    previous = None
    for token in tokens:
        if token and token != previous:
            output.append(alphabet[token - 1])
        previous = token
    return "".join(output)


def layout_key(recording):
    return json.dumps(recording.header.layout)


def fit(train, output, epochs, seed, batch_size):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    transcripts = [normalize_text(recording.header.prompt) for recording in train]
    alphabet = sorted(set("".join(transcripts)))
    ids = {character: index for index, character in enumerate(alphabet, 1)}
    data = [frame_features(recording) for recording in train]
    targets = [torch.tensor([ids[character] for character in text]) for text in transcripts]
    for frames, text in zip(data, transcripts, strict=True):
        repeats = sum(a == b for a, b in zip(text, text[1:]))
        if len(text) + repeats > len(frames):
            raise ValueError("target and repeated characters require more frames than available")
    mean_square = sum(np.square(frames).sum(axis=0) for frames in data)
    scale = np.sqrt(mean_square / sum(map(len, data)))
    scale = np.maximum(scale, max(float(scale.max()) * 0.01, 1e-8))
    sequences = [torch.tensor(frames / scale, dtype=torch.float32) for frames in data]
    model = model_for(len(scale), len(alphabet) + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_function = nn.CTCLoss()
    losses = []
    for _ in range(epochs):
        indices = rng.permutation(len(train))
        epoch_loss = 0.0
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            inputs = [sequences[i] for i in batch]
            labels = [targets[i] for i in batch]
            padded = nn.utils.rnn.pad_sequence(inputs, batch_first=True)
            logits = model(padded).log_softmax(dim=-1).transpose(0, 1)
            loss = loss_function(
                logits, torch.cat(labels), [len(x) for x in inputs], [len(x) for x in labels]
            )
            if not torch.isfinite(loss):
                raise ValueError("CTC training produced a non-finite loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        losses.append(epoch_loss / len(train))
    checkpoint = {
        "model": model.state_dict(),
        "alphabet": alphabet,
        "scale": torch.tensor(scale, dtype=torch.float32),
        "layout": layout_key(train[0]),
        "speakers": sorted({group(recording, "speaker") for recording in train}),
        "sessions": sorted({group(recording, "session") for recording in train}),
        "transcripts": sorted(set(transcripts)),
    }
    with output.open("xb") as stream:
        torch.save(checkpoint, stream)
    return {"train": len(train), "epoch_loss": losses, "checkpoint": str(output)}


def predictions(checkpoint_path, recordings, split_by=None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return predict_loaded(checkpoint, recordings, split_by)


def predict_loaded(checkpoint, recordings, split_by):
    if any(layout_key(recording) != checkpoint["layout"] for recording in recordings):
        raise ValueError("capture layout differs from the CTC model's training layout")
    if split_by:
        used = set(checkpoint["speakers" if split_by == "speaker" else "sessions"])
        overlap = used & {group(recording, split_by) for recording in recordings}
        if overlap:
            raise ValueError(f"{split_by} leakage between train and test: {sorted(overlap)}")
    alphabet = checkpoint["alphabet"]
    scale = checkpoint["scale"]
    model = model_for(len(scale), len(alphabet) + 1)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with torch.inference_mode():
        for recording in recordings:
            inputs = torch.from_numpy(frame_features(recording)).to(torch.float32) / scale
            tokens = model(inputs.unsqueeze(0))[0].argmax(dim=-1).tolist()
            yield decode(tokens, alphabet)


def evaluate(checkpoint_path, recordings, split_by, require_unseen_text=False):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    seen = set(checkpoint["transcripts"])
    if require_unseen_text and any(normalize_text(r.header.prompt) in seen for r in recordings):
        raise ValueError("a reference transcript also appears in CTC training")
    errors = words = 0
    rows = []
    for recording, hypothesis in zip(
        recordings, predict_loaded(checkpoint, recordings, split_by), strict=True
    ):
        reference = recording.header.prompt
        edits, total = word_errors(reference, hypothesis)
        errors += edits
        words += total
        rows.append({"speaker": recording.header.speaker, "reference": reference,
                     "prediction": hypothesis})
    return {
        "baseline": "character-gru-ctc", "source": recordings[0].header.source,
        "split_by": split_by, "test": len(rows), "errors": errors,
        "reference_words": words, "wer": errors / words,
        "unseen_references": sum(normalize_text(row["reference"]) not in seen for row in rows),
        "predictions": rows,
    }
