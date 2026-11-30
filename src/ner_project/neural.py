"""BiLSTM and pretrained Transformer encoders with a common word-level interface."""

from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import LABELS
from .decoding import BIOHead

LABEL_IDS = {name: index for index, name in enumerate(LABELS)}
PAD, UNK = 0, 1
DEFAULT_EMBEDDINGS = Path(__file__).resolve().parents[2] / "data" / "embeddings"


def _word_layout(sentences, device):
    lengths = torch.tensor([len(sentence) for sentence in sentences])
    if not sentences or (lengths == 0).any():
        raise ValueError("The encoder requires nonempty sentences.")
    width = int(lengths.max())
    mask = (torch.arange(width)[None, :] < lengths[:, None]).to(device)
    return lengths, mask


def bert_word_batch(tokenizer, sentences, device, max_positions):
    """Tokenize a sentence batch without truncation and index its first subwords."""
    _, mask = _word_layout(sentences, device)
    encoded = tokenizer(sentences, is_split_into_words=True, padding=True,
                        truncation=False, return_tensors="pt")
    if encoded.input_ids.shape[1] > max_positions:
        raise ValueError(f"Sentence exceeds the encoder limit of {max_positions} subwords; "
                         "segment long input before tagging.")
    indices = torch.zeros(mask.shape, dtype=torch.long)
    for row, sentence in enumerate(sentences):
        word_ids = encoded.word_ids(row)
        first = [i for i, word in enumerate(word_ids)
                 if word is not None and (i == 0 or word != word_ids[i - 1])]
        if [word_ids[i] for i in first] != list(range(len(sentence))):
            raise ValueError("Tokenizer did not produce at least one subword per input word.")
        indices[row, :len(first)] = torch.tensor(first)
    return {"encoded": encoded.to(device), "indices": indices.to(device)}, mask


def glove_key(word, index):
    """GloVe 6B is lowercase. Try the lowercase word, then a digit-normalized form."""
    lower = word.lower()
    if lower in index:
        return lower
    digits = "".join("0" if c.isdigit() else c for c in lower)
    return digits if digits in index else None


@lru_cache(maxsize=2)
def _glove_table(directory, expected):
    from .embeddings import fingerprint, load_glove

    if fingerprint(directory) != expected:
        raise ValueError("The cached GloVe table differs from the one this model was trained with.")
    words, matrix = load_glove(directory)
    # Rows 0 and 1 are reserved for padding and the trained unknown-word vector.
    table = torch.cat([torch.zeros(2, matrix.shape[1]), torch.from_numpy(matrix)])
    return {word: i for i, word in enumerate(words, start=2)}, table


def build_vocab(config, train_rows):
    """Return the BiLSTM lookup tables saved with each checkpoint.

    The original BiLSTM stores a flat word dictionary. Character-aware models store
    word and character dictionaries. GloVe models look up words in the external
    table instead of saving a training vocabulary.
    """
    if config.encoder != "bilstm":
        return {}
    words = {} if config.word_vectors else {
        w: i for i, w in enumerate(sorted({w for r in train_rows for w in r["tokens"]}), start=2)
    }
    if not config.char_dim:
        return words
    chars = sorted({c for r in train_rows for w in r["tokens"] for c in w})
    return {"words": words, "chars": {c: i for i, c in enumerate(chars, start=2)}}


class CharCNN(nn.Module):
    """Character embeddings, one width-3 convolution and max-pooling over each word."""

    def __init__(self, n_chars, char_dim, filters, dropout):
        super().__init__()
        self.embedding = nn.Embedding(n_chars + 2, char_dim, padding_idx=PAD)
        self.conv = nn.Conv1d(char_dim, filters, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, chars):
        batch, width, length = chars.shape
        flat = chars.view(batch * width, length)
        hidden = self.conv(self.dropout(self.embedding(flat)).transpose(1, 2))
        hidden = hidden.masked_fill((flat == PAD)[:, None, :], -torch.inf).amax(-1)
        # Padding words have no characters; give them a zero vector.
        hidden = torch.where(torch.isfinite(hidden), hidden, torch.zeros_like(hidden))
        return hidden.view(batch, width, -1)


class WordTagger(nn.Module):
    def __init__(self, config, vocab, assets: Path, *, initialize_pretrained, embeddings_dir=None):
        super().__init__()
        self.encoder_name = config.encoder
        self.vocab = vocab
        if config.encoder == "bilstm":
            self.char_vocab = vocab["chars"] if config.char_dim else None
            self.word_vocab = vocab["words"] if config.char_dim else vocab
            width = config.embedding_dim
            if config.word_vectors:
                directory = str(Path(embeddings_dir or DEFAULT_EMBEDDINGS).resolve())
                self.glove_index, table = _glove_table(directory, config.word_vectors)
                if table.shape[1] != config.embedding_dim:
                    raise ValueError("embedding_dim must match the GloVe vector width.")
                # Frozen, and not saved with the weights; the manifest checksum identifies it.
                self.register_buffer("glove", table, persistent=False)
                self.unknown = nn.Parameter(torch.zeros(config.embedding_dim))
            else:
                self.glove_index = None
                self.embedding = nn.Embedding(len(self.word_vocab) + 2, config.embedding_dim,
                                              padding_idx=PAD)
            if config.char_dim:
                self.chars = CharCNN(len(self.char_vocab), config.char_dim, config.char_filters,
                                     config.embedding_dropout)
                width += config.char_filters
            # Identity keeps the original BiLSTM's random-number stream unchanged.
            self.input_dropout = (nn.Dropout(config.embedding_dropout) if config.embedding_dropout
                                  else nn.Identity())
            self.encoder = nn.LSTM(width, config.hidden_dim // 2, batch_first=True, bidirectional=True)
            width = config.hidden_dim
        else:
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            if initialize_pretrained:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    config.model_name, revision=config.model_revision, use_fast=True
                )
                self.encoder = AutoModel.from_pretrained(config.model_name, revision=config.model_revision)
                self.tokenizer.save_pretrained(assets)
                self.encoder.config.save_pretrained(assets)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True)
                self.encoder = AutoModel.from_config(
                    AutoConfig.from_pretrained(assets, local_files_only=True)
                )
            if not self.tokenizer.is_fast:
                raise ValueError("Word alignment requires a fast tokenizer.")
            width = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(width, len(LABELS))
        self.head = BIOHead(LABELS, learn_transitions=config.head == "crf")

    def word_id(self, word):
        if self.glove_index is not None:
            key = glove_key(word, self.glove_index)
            return UNK if key is None else self.glove_index[key]
        return self.word_vocab.get(word, UNK)

    def batch(self, sentences, device, replace=None):
        """Map each word to one position, with all padding to the right.

        ``replace`` optionally names training words that are swapped for the
        unknown-word index with a given probability, as ``(words, probability)``.
        """
        if self.encoder_name == "bert":
            return bert_word_batch(self.tokenizer, sentences, device,
                                   self.encoder.config.max_position_embeddings)
        lengths, mask = _word_layout(sentences, device)
        ids = torch.zeros(mask.shape, dtype=torch.long)
        for row, sentence in enumerate(sentences):
            ids[row, :len(sentence)] = torch.tensor([self.word_id(w) for w in sentence])
        if replace is not None:
            words, probability = replace
            candidates = torch.zeros(mask.shape, dtype=torch.bool)
            for row, sentence in enumerate(sentences):
                candidates[row, :len(sentence)] = torch.tensor([w in words for w in sentence])
            # Uses the global CPU generator, which each checkpoint saves and restores.
            ids[candidates & (torch.rand(ids.shape) < probability)] = UNK
        inputs = {"ids": ids.to(device), "lengths": lengths}
        if self.char_vocab is not None:
            longest = max(len(w) for sentence in sentences for w in sentence)
            chars = torch.zeros((*mask.shape, longest), dtype=torch.long)
            for row, sentence in enumerate(sentences):
                for col, word in enumerate(sentence):
                    chars[row, col, :len(word)] = torch.tensor([self.char_vocab.get(c, UNK) for c in word])
            inputs["chars"] = chars.to(device)
        return inputs, mask

    def forward(self, batch):
        if self.encoder_name == "bilstm":
            ids = batch["ids"]
            if self.glove_index is not None:
                words = self.glove[ids]
                words = torch.where((ids == UNK)[..., None], self.unknown.expand_as(words), words)
            else:
                words = self.embedding(ids)
            if self.char_vocab is not None:
                words = torch.cat([words, self.chars(batch["chars"])], dim=-1)
            words = self.input_dropout(words)
            packed = pack_padded_sequence(words, batch["lengths"], batch_first=True,
                                          enforce_sorted=False)
            hidden, _ = self.encoder(packed)
            words, _ = pad_packed_sequence(hidden, batch_first=True)
        else:
            subwords = self.encoder(**batch["encoded"]).last_hidden_state
            indices = batch["indices"].unsqueeze(-1).expand(-1, -1, subwords.size(-1))
            words = subwords.gather(1, indices)
        return self.classifier(self.dropout(words))
