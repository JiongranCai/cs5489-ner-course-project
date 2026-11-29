"""Frozen BERT word representations with and without train-only PCA."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer

from .data import LABELS
from .decoding import BIOHead
from .neural import bert_word_batch
from .metrics import score_sequences



class FrozenWords:
    """One first-piece vector per input word; rejects lossy alignment."""
    def __init__(self, source, device):
        self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
        self.encoder = AutoModel.from_pretrained(source).to(device).eval()
        self.device = device

    @torch.no_grad()
    def encode(self, sentences, batch_size):
        result = []
        for offset in range(0, len(sentences), batch_size):
            batch = sentences[offset:offset + batch_size]
            inputs, mask = bert_word_batch(self.tokenizer, batch, self.device,
                                          self.encoder.config.max_position_embeddings)
            hidden = self.encoder(**inputs["encoded"]).last_hidden_state
            indices = inputs["indices"].unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
            words = hidden.gather(1, indices)
            result.extend(row[valid].float().cpu() for row, valid in zip(words, mask))
        return result


class _Probe(nn.Module):
    def __init__(self, width, head):
        super().__init__()
        self.emission = nn.Linear(width, len(LABELS))
        self.decoder = BIOHead(LABELS, learn_transitions=(head == "crf"))


def _padded(items, indices, device):
    rows = [items[i] for i in indices]
    values = pad_sequence(rows, batch_first=True).to(device)
    lengths = torch.tensor([len(row) for row in rows], device=device)
    mask = torch.arange(values.shape[1], device=device)[None, :] < lengths[:, None]
    return values, mask


@torch.no_grad()
def _predict(model, features, device, batch_size):
    model.eval()
    result = []
    for start in range(0, len(features), batch_size):
        ids = range(start, min(start + batch_size, len(features)))
        rows, mask = _padded(features, ids, device)
        sequences = model.decoder.decode(model.emission(rows), mask, constrained=True)
        result.extend([[LABELS[idx] for idx in seq] for seq in sequences])
    return result


def _projection(train_vectors, dimensions, seed):
    # Sample individual training tokens uniformly, including outside-entity words.
    total = sum(len(row) for row in train_vectors)
    n_sample = min(20000, total)
    if dimensions > min(n_sample, train_vectors[0].shape[-1]):
        raise ValueError("PCA dimension must fit the training token count and encoder width.")
    selected = np.sort(np.random.default_rng(seed).choice(total, n_sample, replace=False))
    chunks, start = [], 0
    for row in train_vectors:
        end = start + len(row)
        local = selected[np.searchsorted(selected, start):np.searchsorted(selected, end)] - start
        if len(local):
            chunks.append(row[local])
        start = end
    pca = PCA(n_components=dimensions, svd_solver="randomized", random_state=seed)
    pca.fit(torch.cat(chunks).numpy())
    return torch.from_numpy(pca.mean_.copy()), torch.from_numpy(pca.components_.copy())


def _transform(rows, mean, axes):
    return rows if axes is None else [(row - mean) @ axes.T for row in rows]


def train_probes(train, dev, output, *, encoder_name="google-bert/bert-base-cased",
                 dimensions=64, epochs=5, batch_size=16, seed=42, device="cpu"):
    """Run the complete paired ablation in a new directory and return dev scores."""
    if not train or not dev or min(dimensions, epochs, batch_size) < 1:
        raise ValueError("Provide non-empty train and dev records and positive training settings.")
    torch.manual_seed(seed)
    backbone = FrozenWords(encoder_name, device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    backbone.encoder.save_pretrained(output / "encoder")
    backbone.tokenizer.save_pretrained(output / "encoder")
    x = backbone.encode([r["tokens"] for r in train], batch_size)
    v = backbone.encode([r["tokens"] for r in dev], batch_size)
    del backbone
    tag_ids = {tag: idx for idx, tag in enumerate(LABELS)}
    y = [torch.tensor([tag_ids[t] for t in r["tags"]]) for r in train]
    gold = [r["tags"] for r in dev]
    pca_mean, pca_axes = _projection(x, dimensions, seed)
    summary = []
    for representation, mean, axes in (("original", None, None), ("pca", pca_mean, pca_axes)):
        tx, vx = _transform(x, mean, axes), _transform(v, mean, axes)
        for head in ("softmax", "crf"):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = _Probe(tx[0].shape[-1], head).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            best, history = -1.0, []
            name = f"{representation}-{head}"
            for epoch in range(1, epochs + 1):
                model.train()
                order = rng.permutation(len(y))
                for i in range(0, len(order), batch_size):
                    ids = order[i:i + batch_size]
                    rows, mask = _padded(tx, ids, device)
                    tags, _ = _padded(y, ids, device)
                    optimizer.zero_grad()
                    loss = model.decoder.loss(model.emission(rows), tags, mask)
                    loss.backward()
                    optimizer.step()
                pred = _predict(model, vx, device, batch_size)
                f1 = score_sequences(gold, pred)["f1"]
                history.append({"epoch": epoch, "dev_f1": f1})
                if f1 > best:
                    best = f1
                    payload = dict(state=model.state_dict(), tags=LABELS, head=head,
                                   width=tx[0].shape[-1], mean=mean, axes=axes, epoch=epoch)
                    temporary = output / f"{name}.tmp"
                    torch.save(payload, temporary)
                    temporary.replace(output / f"{name}.pt")
            summary.append(dict(name=name, dev_f1=best, history=history))
    report = dict(encoder=str(encoder_name), dimensions=dimensions, pca_fit_tokens=min(20000, sum(map(len, x))),
                  epochs=epochs, batch_size=batch_size, seed=seed, device=str(device),
                  n_train=len(train), n_dev=len(dev), results=summary)
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return summary


def load_probe(output, name, device="cpu"):
    """Load a saved probe and return a callable taking one list of words."""
    output = Path(output)
    checkpoint = torch.load(output / f"{name}.pt", map_location="cpu", weights_only=True)
    if checkpoint["tags"] != LABELS:
        raise ValueError("Probe checkpoint and installed tag vocabulary differ.")
    backbone = FrozenWords(output / "encoder", device)
    model = _Probe(checkpoint["width"], checkpoint["head"]).to(device)
    model.load_state_dict(checkpoint["state"])

    def predict(tokens):
        if not tokens:
            return []
        vectors = backbone.encode([tokens], batch_size=1)
        x = _transform(vectors, checkpoint["mean"], checkpoint["axes"])
        return _predict(model, x, device, batch_size=1)[0]

    return predict
