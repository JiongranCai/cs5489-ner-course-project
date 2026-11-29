"""Frozen BERT word representations with and without train-only PCA."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from sklearn.decomposition import PCA
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer

from .data import LABELS
from .decoding import BIOHead
from .metrics import score_sequences
from .neural import bert_word_batch
from .training import _write


class FrozenWords:
    """One first-piece vector per input word; rejects lossy alignment."""
    def __init__(self, source, device, revision=None):
        self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, revision=revision)
        self.encoder = AutoModel.from_pretrained(source, revision=revision).to(device).eval()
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


def fit_projection(train_vectors, dimensions, seed):
    """Fit PCA to a uniform sample of training words and return the retained variance."""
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
    return (torch.from_numpy(pca.mean_.copy()), torch.from_numpy(pca.components_.copy()),
            float(pca.explained_variance_ratio_.sum()))


def project_words(rows, mean, axes):
    return rows if axes is None else [(row - mean) @ axes.T for row in rows]


def fit_probe(train_vectors, dev_vectors, train_tags, gold, directory, name, *,
              head, seed, epochs, batch_size, device, mean=None, axes=None, experiment):
    """Train one head, restoring the optimizer and selected epoch when resuming."""
    if head not in {"softmax", "crf"} or min(epochs, batch_size) < 1:
        raise ValueError("Provide a softmax or crf head, positive epochs and positive batch size.")
    if (not train_vectors or not dev_vectors
            or len(train_vectors) != len(train_tags) or len(dev_vectors) != len(gold)):
        raise ValueError("Each training or development feature sequence needs a label sequence.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    best_path = directory / f"{name}.pt"
    last_path = directory / f"{name}-last.pt"
    settings = dict(experiment=experiment, head=head, seed=seed, batch_size=batch_size,
                    width=train_vectors[0].shape[-1], name=name)
    with FileLock(directory / ".train.lock", timeout=0):
        torch.manual_seed(seed)
        model = _Probe(settings["width"], head).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        history, best = [], None
        if last_path.is_file():
            last = torch.load(last_path, weights_only=True, map_location="cpu")
            if last["settings"] != settings or epochs < last["epoch"]:
                raise ValueError(f"Incompatible run settings in {directory.name}/{name}")
            model.load_state_dict(last["state"])
            optimizer.load_state_dict(last["optimizer"])
            best, history = last["best"], last["history"]
            # last.pt is published first and can reconstruct a missing or stale best.
            saved_epoch = (torch.load(best_path, weights_only=True, map_location="cpu")["epoch"]
                           if best_path.exists() else 0)
            if saved_epoch != best["epoch"]:
                _write(best_path, lambda path: torch.save(best, path))
        for epoch in range(len(history) + 1, epochs + 1):
            model.train()
            order = np.random.default_rng(seed + epoch).permutation(len(train_tags))
            for start in range(0, len(order), batch_size):
                ids = order[start:start + batch_size]
                rows, mask = _padded(train_vectors, ids, device)
                tags, _ = _padded(train_tags, ids, device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.decoder.loss(model.emission(rows), tags, mask)
                loss.backward()
                optimizer.step()
            predicted = _predict(model, dev_vectors, device, batch_size)
            f1 = score_sequences(gold, predicted)["f1"]
            history.append(dict(epoch=epoch, dev_f1=f1))
            if best is None or f1 > best["dev_f1"]:
                best = dict(state=deepcopy(model.state_dict()), tags=LABELS, head=head,
                            width=settings["width"], mean=mean, axes=axes, epoch=epoch, dev_f1=f1)
            last = dict(settings=settings, epoch=epoch, state=model.state_dict(), best=best,
                        optimizer=optimizer.state_dict(), history=history)
            _write(last_path, lambda path: torch.save(last, path))
            if best["epoch"] == epoch:
                _write(best_path, lambda path: torch.save(best, path))
        return dict(name=name, dev_f1=best["dev_f1"], best_epoch=best["epoch"], history=history)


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
    pca_mean, pca_axes, variance = fit_projection(x, dimensions, seed)
    summary = []
    for representation, mean, axes in (("original", None, None), ("pca", pca_mean, pca_axes)):
        tx, vx = project_words(x, mean, axes), project_words(v, mean, axes)
        for head in ("softmax", "crf"):
            result = fit_probe(tx, vx, y, gold, output, f"{representation}-{head}",
                               head=head, seed=seed, epochs=epochs, batch_size=batch_size,
                               device=device, mean=mean, axes=axes, experiment=str(encoder_name))
            summary.append(result)
    report = dict(encoder=str(encoder_name), dimensions=dimensions, pca_fit_tokens=min(20000, sum(map(len, x))),
                  epochs=epochs, batch_size=batch_size, seed=seed, explained_variance=variance,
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
        x = project_words(vectors, checkpoint["mean"], checkpoint["axes"])
        return _predict(model, x, device, batch_size=1)[0]

    return predict
