"""Train word-level NER models, resume at epoch boundaries and reload saved runs."""

import hashlib
import json
import os
import pickle
import tempfile
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from filelock import FileLock

from .data import LABELS, to_iob2
from .metrics import score_sequences
from .neural import LABEL_IDS, WordTagger, build_vocab


@dataclass(frozen=True)
class TrainConfig:
    encoder: str = "bilstm"
    head: str = "softmax"
    model_name: str = "google-bert/bert-base-cased"
    epochs: int = 5
    batch_size: int = 16
    seed: int = 42
    device: str = "auto"
    learning_rate: float | None = None  # BERT 3e-5, BiLSTM 1e-3
    embedding_dim: int = 100
    hidden_dim: int = 128
    dropout: float = 0.1
    precision: str = "fp32"
    patience: int | None = None
    model_revision: str | None = None
    transition_learning_rate: float | None = None
    # BiLSTM representation options. The defaults reproduce the original BiLSTM.
    char_dim: int = 0  # character embedding width; 0 disables the character CNN
    char_filters: int = 0
    embedding_dropout: float = 0.0  # dropout on the concatenated word representation
    unk_replace: float = 0.0  # chance of replacing a training singleton with the unknown word
    word_vectors: str | None = None  # SHA-256 of the cached, frozen GloVe table

    _OPTIONAL = {"model_revision": None, "transition_learning_rate": None, "char_dim": 0,
                 "char_filters": 0, "embedding_dropout": 0.0, "unk_replace": 0.0,
                 "word_vectors": None}

    def as_checkpoint_config(self):
        """Omit unused optional settings so older experiment checkpoints still resume."""
        settings = asdict(self)
        for key, default in self._OPTIONAL.items():
            if settings[key] == default:
                settings.pop(key)
        return settings

    def __post_init__(self):
        # Store portable, weights-only-loadable metadata for local model paths.
        object.__setattr__(self, "model_name", str(self.model_name))
        if self.encoder not in {"bilstm", "bert"} or self.head not in {"softmax", "crf"}:
            raise ValueError("Choose bilstm/bert and softmax/crf.")
        if self.batch_size < 1 or self.epochs < 1 or not 0 <= self.dropout < 1:
            raise ValueError("Expected positive batch_size, epochs and dropout in [0,1).")
        if self.embedding_dim < 1 or self.hidden_dim < 2 or self.hidden_dim % 2:
            raise ValueError("Expected positive embedding_dim and a positive, even hidden_dim.")
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.transition_learning_rate is not None and (self.head != "crf" or self.transition_learning_rate <= 0):
            raise ValueError("A separate transition learning rate requires a CRF and a positive rate.")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience is a positive number of completed epochs or None.")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("precision must be fp32 or bf16.")
        bilstm_options = (self.char_dim, self.char_filters, self.embedding_dropout,
                          self.unk_replace, self.word_vectors)
        if self.encoder != "bilstm" and any(bilstm_options):
            raise ValueError("Character, GloVe and unknown-word options apply to the BiLSTM only.")
        if self.char_dim < 0 or self.char_filters < 0 or bool(self.char_dim) != bool(self.char_filters):
            raise ValueError("Set char_dim and char_filters together, both positive, or neither.")
        if not 0 <= self.embedding_dropout < 1 or not 0 <= self.unk_replace <= 1:
            raise ValueError("embedding_dropout must be in [0,1) and unk_replace in [0,1].")


def _device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in the current process.")
    return device


def data_fingerprint(records):
    """Validate the labeled sentences and hash their ordered words and IOB2 tags."""
    if not records:
        raise ValueError("Both training and validation sets need at least one sentence.")
    digest = hashlib.sha256()
    for row in records:
        tokens, tags = row["tokens"], row["tags"]
        if not tokens or len(tokens) != len(tags) or list(tags) != to_iob2(tags):
            raise ValueError("Each sentence needs one valid IOB2 label per token.")
        digest.update(json.dumps([tokens, tags], ensure_ascii=False).encode("utf8") + b"\n")
    return digest.hexdigest()


def _write(path, write_to):
    """Use rename within one filesystem so interruptions preserve the prior file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as f:
        temporary = Path(f.name)
    try:
        write_to(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json(path, value):
    _write(path, lambda p: p.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8"))


def _read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format_version"] != 1 or tuple(state["labels"]) != LABELS:
        raise ValueError("Unsupported NER checkpoint format or label mapping.")
    return state


def _publish_best(run, state):
    keys = ("format_version", "labels", "config", "vocab", "weights", "epoch", "data_sha256")
    best = {key: state[key] for key in keys}
    best["dev_f1"] = state["history"][-1]["dev_f1"]
    _write(run / "best.pt", lambda path: torch.save(best, path))


def _restore_best(run, state):
    """Keep a published best checkpoint stable across notebook reruns; repair interrupted writes."""
    path = run / "best.pt"
    if state["best_epoch"] != state["epoch"]:
        if not path.is_file():
            raise FileNotFoundError("Missing best.pt for an earlier epoch. Restore it from backup.")
        return
    try:
        # Mapped weights can be checked against last.pt without allocating another model.
        best = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        keys = ("epoch", "data_sha256", "labels", "config", "vocab", "format_version")
        if (all(best[k] == state[k] for k in keys)
                and best["dev_f1"] == state["history"][-1]["dev_f1"]
                and best["weights"].keys() == state["weights"].keys()
                and all(torch.equal(tensor, best["weights"][k]) for k, tensor in state["weights"].items())):
            return
    except (FileNotFoundError, EOFError, KeyError, RuntimeError, pickle.UnpicklingError):
        pass
    _publish_best(run, state)


class Predictor:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    @torch.inference_mode()
    def predict_many(self, sentences, constrained=True, batch_size=16):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.model.eval()
        result = [[] for _ in sentences]
        nonempty = [i for i, tokens in enumerate(sentences) if tokens]
        for start in range(0, len(nonempty), batch_size):
            indices = nonempty[start:start + batch_size]
            inputs, mask = self.model.batch([sentences[i] for i in indices], self.device)
            paths = self.model.head.decode(self.model(inputs), mask, constrained=constrained)
            for index, path in zip(indices, paths):
                result[index] = [LABELS[tag] for tag in path]
        return result

    def predict(self, tokens, constrained=True):
        return self.predict_many([tokens], constrained=constrained)[0]


def load_predictor(run_dir, device="cpu", embeddings_dir=None):
    """Load best.pt plus encoder/ for BERT, without a network connection.

    A GloVe BiLSTM also reads the cached vector table, verified by its checksum.
    """
    run = Path(run_dir)
    state = _read_checkpoint(run / "best.pt")
    device = _device(device)
    model = WordTagger(TrainConfig(**state["config"]), state["vocab"], run / "encoder",
                       initialize_pretrained=False, embeddings_dir=embeddings_dir)
    model.load_state_dict(state["weights"])
    return Predictor(model.to(device).eval(), device)


def _evaluate(model, dev, device, batch_size):
    model.eval()
    gold = [row["tags"] for row in dev]
    predictions = {True: []}
    if not model.head.learn_transitions:
        predictions[False] = []
    with torch.inference_mode():
        for start in range(0, len(dev), batch_size):
            inputs, mask = model.batch([r["tokens"] for r in dev[start:start + batch_size]], device)
            logits = model(inputs)
            for constrained, output in predictions.items():
                for path in model.head.decode(logits, mask, constrained=constrained):
                    output.append([LABELS[tag] for tag in path])
    return {("dev_f1" if constrained else "dev_f1_greedy"): score_sequences(gold, pred)["f1"]
            for constrained, pred in predictions.items()}


def _train_epoch(model, train_rows, order, optimizer, config, device, replace=None):
    model.train()
    total_loss, n_words = 0.0, 0
    for start in range(0, len(order), config.batch_size):
        rows = [train_rows[i] for i in order[start:start + config.batch_size]]
        inputs, mask = model.batch([row["tokens"] for row in rows], device, replace=replace)
        labels = torch.zeros(mask.shape, dtype=torch.long)
        for i, row in enumerate(rows):
            ids = [LABEL_IDS[tag] for tag in row["tags"]]
            labels[i, :len(ids)] = torch.tensor(ids)
        optimizer.zero_grad(set_to_none=True)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if config.precision == "bf16" else nullcontext()
        with amp:
            logits = model(inputs)
        loss = model.head.loss(logits, labels.to(device), mask)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss. The last completed epoch is recoverable.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        words = sum(len(r["tags"]) for r in rows)
        total_loss += loss.item() * words
        n_words += words
    return total_loss / n_words


def train(train_records, dev_records, run_dir, config=None, resume=False, embeddings_dir=None):
    """Return epoch history. Resume reads last.pt; config.epochs is the total target."""
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(run / ".train.lock", timeout=0):
        return _train(run, list(train_records), list(dev_records), config, resume, embeddings_dir)


def _train(run, train_rows, dev, config, resume, embeddings_dir):
    fingerprints = {"train": data_fingerprint(train_rows), "dev": data_fingerprint(dev)}
    state = _read_checkpoint(run / "last.pt") if resume else None
    if not resume and any(path.name != ".train.lock" for path in run.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {run}. Choose a new run or resume.")
    config = config or (TrainConfig(**state["config"]) if state else TrainConfig())
    device = _device(config.device)
    if config.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 training requires a compatible CUDA GPU.")
    torch.manual_seed(config.seed)

    if state:
        resumed_config = config.as_checkpoint_config()
        mutable = {"epochs", "device", "patience"}
        if ({k: v for k, v in resumed_config.items() if k not in mutable}
                != {k: v for k, v in state["config"].items() if k not in mutable}):
            raise ValueError("Only epochs, device and patience may change on resume.")
        if fingerprints != state["data_sha256"]:
            raise ValueError("Data or sentence order changed since the saved checkpoint.")
        if config.epochs < state["epoch"]:
            raise ValueError("Requested total epochs precedes the saved epoch.")
        vocab = state["vocab"]
    else:
        vocab = build_vocab(config, train_rows)

    model = WordTagger(config, vocab, run / "encoder", initialize_pretrained=not resume,
                       embeddings_dir=embeddings_dir).to(device)
    replace = None
    if config.unk_replace:
        # Training singletons stand in for words the model will not have seen.
        counts = Counter(w for r in train_rows for w in r["tokens"])
        replace = ({w for w, n in counts.items() if n == 1}, config.unk_replace)
    lr = config.learning_rate or (3e-5 if config.encoder == "bert" else 1e-3)
    parameters = model.parameters()
    if config.transition_learning_rate is not None:
        parameters = [
            {"params": [p for name, p in model.named_parameters() if not name.startswith("head.")]},
            {"params": model.head.parameters(), "lr": config.transition_learning_rate},
        ]
    optimizer = torch.optim.AdamW(parameters, lr=lr, foreach=False,
                                  fused=(config.encoder == "bert" and device.type == "cuda"))
    history, best_epoch = [], 0
    if state:
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_epoch = state["history"], state["best_epoch"]
        torch.set_rng_state(state["rng_cpu"])
        if device.type == "cuda" and state["rng_cuda"] is not None:
            torch.cuda.set_rng_state(state["rng_cuda"], device)
        # Repair derivative artifacts if the process stopped after last.pt was published.
        _restore_best(run, state)
        _json(run / "metrics.json", history)
        del state

    _json(run / "config.json", {"config": config.as_checkpoint_config(), "labels": LABELS,
                                "data_sha256": fingerprints})
    for epoch in range(len(history) + 1, config.epochs + 1):
        if config.patience is not None and history and len(history) - best_epoch >= config.patience:
            break
        generator = torch.Generator().manual_seed(config.seed + epoch)
        order = torch.randperm(len(train_rows), generator=generator).tolist()
        loss = _train_epoch(model, train_rows, order, optimizer, config, device, replace)
        scores = _evaluate(model, dev, device, config.batch_size)
        if best_epoch == 0 or scores["dev_f1"] > history[best_epoch - 1]["dev_f1"]:
            best_epoch = epoch
        history.append({"epoch": epoch, "train_loss": loss, **scores})
        checkpoint = {"format_version": 1, "epoch": epoch, "best_epoch": best_epoch,
                      "config": config.as_checkpoint_config(), "labels": list(LABELS), "data_sha256": fingerprints,
                      "vocab": vocab, "weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "history": history, "rng_cpu": torch.get_rng_state(),
                      "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        _write(run / "last.pt", lambda path: torch.save(checkpoint, path))
        if epoch == best_epoch:
            _publish_best(run, checkpoint)
        _json(run / "metrics.json", history)
    return history


def _worker_init(threads):
    torch.set_num_threads(threads)


def train_many(jobs, workers=3, threads=2):
    """Train independent runs in parallel worker processes and return their histories.

    ``jobs`` maps a key to the keyword arguments of :func:`train`. Each run keeps its
    own seed, data order, lock file and checkpoints, so a run's result does not depend
    on which other runs share the GPU. Workers use the spawn start method, which CUDA
    requires.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if not jobs:
        return {}
    context = multiprocessing.get_context("spawn")
    results = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=context,
                             initializer=_worker_init, initargs=(threads,)) as pool:
        futures = {pool.submit(train, **arguments): key for key, arguments in jobs.items()}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return {key: results[key] for key in jobs}
