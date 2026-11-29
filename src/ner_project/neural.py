"""BiLSTM and pretrained Transformer encoders with a common word-level interface."""

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import LABELS
from .decoding import BIOHead

LABEL_IDS = {name: index for index, name in enumerate(LABELS)}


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


class WordTagger(nn.Module):
    def __init__(self, config, vocab, assets: Path, *, initialize_pretrained):
        super().__init__()
        self.encoder_name = config.encoder
        self.vocab = vocab
        if config.encoder == "bilstm":
            self.embedding = nn.Embedding(len(vocab) + 2, config.embedding_dim, padding_idx=0)
            self.encoder = nn.LSTM(config.embedding_dim, config.hidden_dim // 2,
                                   batch_first=True, bidirectional=True)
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

    def batch(self, sentences, device):
        """Map each word to one position, with all padding to the right."""
        if self.encoder_name == "bert":
            return bert_word_batch(self.tokenizer, sentences, device,
                                   self.encoder.config.max_position_embeddings)
        lengths, mask = _word_layout(sentences, device)
        ids = torch.zeros(mask.shape, dtype=torch.long)
        for row, sentence in enumerate(sentences):
            ids[row, :len(sentence)] = torch.tensor([self.vocab.get(w, 1) for w in sentence])
        return {"ids": ids.to(device), "lengths": lengths}, mask

    def forward(self, batch):
        if self.encoder_name == "bilstm":
            words = self.embedding(batch["ids"])
            packed = pack_padded_sequence(words, batch["lengths"], batch_first=True,
                                          enforce_sorted=False)
            hidden, _ = self.encoder(packed)
            words, _ = pad_packed_sequence(hidden, batch_first=True)
        else:
            subwords = self.encoder(**batch["encoded"]).last_hidden_state
            indices = batch["indices"].unsqueeze(-1).expand(-1, -1, subwords.size(-1))
            words = subwords.gather(1, indices)
        return self.classifier(self.dropout(words))
