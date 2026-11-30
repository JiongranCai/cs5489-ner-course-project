"""Regression checks for resuming training, rerunning notebooks and reloading saved runs."""

import hashlib
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
import numpy as np
from transformers import BertConfig, BertModel, BertTokenizerFast

from ner_project.probe import fit_probe
from ner_project.training import TrainConfig, load_predictor, train


class TestCheckpointHandoff(unittest.TestCase):
    def test_probe_resume_reproduces_uninterrupted_training_and_restores_best(self):
        vectors = [torch.tensor([[0.5, 1.0], [0.0, 0.4]]), torch.tensor([[1.0, 0.0]])]
        labels = [torch.tensor([1, 2]), torch.tensor([0])]
        gold = [["B-PER", "I-PER"], ["O"]]
        options = dict(head="crf", seed=13, batch_size=1, device="cpu", experiment="tiny")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def fit(folder, epochs):
                return fit_probe(vectors, vectors, labels, gold, root / folder, "crf",
                                 epochs=epochs, **options)
            expected = fit("continuous", 2)
            fit("resumed", 1)
            (root / "resumed/crf.pt").unlink()
            self.assertEqual(fit("resumed", 2), expected)
            for filename in ("crf.pt", "crf-last.pt"):
                left, right = (torch.load(root / folder / filename, weights_only=True)["state"]
                               for folder in ("continuous", "resumed"))
                for key in left:
                    self.assertTrue(torch.equal(left[key], right[key]), key)

    def test_rerunning_completed_notebook_preserves_or_recovers_best(self):
        records = [{"tokens": ["Jane"], "tags": ["B-PER"]}]
        config = TrainConfig(epochs=1, device="cpu", embedding_dim=4, hidden_dim=4)
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "bilstm"
            history = train(records, records, run, config)
            path = run / "best.pt"
            original = path.read_bytes()
            self.assertEqual(train(records, records, run, config, resume=True), history)
            self.assertEqual(path.read_bytes(), original)

            expected = load_predictor(run).predict(["Jane"])
            path.unlink()
            self.assertEqual(train(records, records, run, config, resume=True), history)
            self.assertEqual(load_predictor(run).predict(["Jane"]), expected)

    def test_moved_bert_run_restores_without_original_weights(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "original-base"
            source.mkdir()
            # Splitting York -> Y + ##ork exercises the word-level CRF alignment.
            words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "New", "Y", "##ork", "works"]
            (source / "vocab.txt").write_text("\n".join(words) + "\n", encoding="utf8")
            tokenizer = BertTokenizerFast(vocab_file=str(source / "vocab.txt"), do_lower_case=False)
            tokenizer.save_pretrained(source)
            bert_config = BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=32)
            BertModel(bert_config).save_pretrained(source)
            data = [{"tokens": ["New", "York"], "tags": ["B-LOC", "I-LOC"]},
                    {"tokens": ["works"], "tags": ["O"]}]
            config = TrainConfig(encoder="bert", head="crf", model_name=str(source), batch_size=2,
                                 epochs=1, device="cpu")
            run = root / "first-machine"
            train(data, data, run, config)
            before = load_predictor(run).predict(data[0]["tokens"])
            self.assertEqual(len(before), 2)
            two_epochs = replace(config, epochs=2)
            continuous = root / "continuous"
            expected = train(data, data, continuous, two_epochs)
            sensitivity = root / "separate-rate"
            train(data, data, sensitivity, replace(config, transition_learning_rate=0.001))
            payload = torch.load(sensitivity / "last.pt", weights_only=True)
            base_group, transition_group = payload["optimizer"]["param_groups"]
            self.assertEqual((base_group["lr"], transition_group["lr"]), (3e-5, 0.001))
            self.assertEqual(len(transition_group["params"]), 3)
            with self.assertRaisesRegex(ValueError, "may change on resume"):
                train(data, data, sensitivity, two_epochs, resume=True)

            copied = root / "new-machine"
            shutil.move(run, copied)
            shutil.rmtree(source)
            self.assertEqual(load_predictor(copied).predict(data[0]["tokens"]), before)
            self.assertEqual(train(data, data, copied, two_epochs, resume=True), expected)
            latest = torch.load(copied / "last.pt", map_location="cpu", weights_only=True)
            reference = torch.load(continuous / "last.pt", map_location="cpu", weights_only=True)
            for key, tensor in reference["weights"].items():
                self.assertTrue(torch.equal(latest["weights"][key], tensor), key)
            with self.assertRaisesRegex(ValueError, "Data or sentence order changed"):
                train(data[::-1], data, copied, two_epochs, resume=True)


def _tiny_glove(directory, scale=10):
    """Write a three-word vector cache in the layout produced by prepare_glove."""
    directory.mkdir(parents=True)
    words = ["jane", "london", "0000"]
    np.save(directory / "glove.6B.100d.npy", np.arange(12, dtype=np.float32).reshape(3, 4) / scale)
    (directory / "glove.6B.100d.words.json").write_text(json.dumps(words))
    digest = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
              for name in ("glove.6B.100d.npy", "glove.6B.100d.words.json")}
    (directory / "glove.6B.100d.manifest.json").write_text(json.dumps(
        {"matrix_sha256": digest["glove.6B.100d.npy"],
         "words_sha256": digest["glove.6B.100d.words.json"]}))
    return digest["glove.6B.100d.npy"]


class TestBiLSTMRepresentations(unittest.TestCase):
    data = [{"tokens": ["Jane", "visited", "London", "in", "1996"],
             "tags": ["B-PER", "O", "B-LOC", "O", "O"]},
            {"tokens": ["Jane", "left"], "tags": ["B-PER", "O"]}]

    def test_original_settings_keep_their_checkpoint_keys(self):
        keys = set(TrainConfig().as_checkpoint_config())
        self.assertEqual(keys, {"encoder", "head", "model_name", "epochs", "batch_size", "seed",
                                "device", "learning_rate", "embedding_dim", "hidden_dim",
                                "dropout", "precision", "patience"})

    def test_unknown_word_vector_is_trained_by_singleton_replacement(self):
        base = dict(epochs=2, device="cpu", embedding_dim=4, hidden_dim=4, batch_size=2,
                    learning_rate=0.05)
        with tempfile.TemporaryDirectory() as temp:
            trained = {}
            for name, rate in (("never", 0.0), ("always", 1.0)):
                run = Path(temp) / name
                train(self.data, self.data, run, TrainConfig(unk_replace=rate, **base))
                state = torch.load(run / "best.pt", weights_only=True)
                trained[name] = state["weights"]["embedding.weight"][1]
            torch.manual_seed(42)
            # Without replacement the unknown row keeps its initial value up to weight decay.
            initial = torch.nn.Embedding(len({w for r in self.data for w in r["tokens"]}) + 2, 4,
                                         padding_idx=0).weight[1].detach()
            self.assertTrue(torch.allclose(trained["never"], initial, atol=1e-3))
            self.assertFalse(torch.allclose(trained["always"], initial, atol=1e-2))

    def test_glove_character_model_resumes_and_tags_unseen_words(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fingerprint = _tiny_glove(root / "glove")
            config = TrainConfig(head="crf", epochs=2, device="cpu", embedding_dim=4, hidden_dim=6,
                                 batch_size=1, char_dim=3, char_filters=5, embedding_dropout=0.5,
                                 dropout=0.5, unk_replace=0.5, word_vectors=fingerprint)
            options = dict(embeddings_dir=root / "glove")
            expected = train(self.data, self.data, root / "continuous", config, **options)
            train(self.data, self.data, root / "resumed", replace(config, epochs=1), **options)
            self.assertEqual(train(self.data, self.data, root / "resumed", config, resume=True,
                                   **options), expected)
            state = torch.load(root / "resumed/best.pt", weights_only=True)
            self.assertNotIn("glove", state["weights"])
            self.assertEqual(state["vocab"]["words"], {})
            predictor = load_predictor(root / "resumed", **options)
            self.assertEqual(len(predictor.predict(["Zanzibar", "été", "1997"])), 3)
            self.assertEqual(predictor.model.word_id("LONDON"), predictor.model.word_id("london"))
            self.assertEqual(predictor.model.word_id("1997"), predictor.model.word_id("0000"))
            self.assertEqual(predictor.model.word_id("Zanzibar"), 1)
            _tiny_glove(root / "other", scale=20)
            with self.assertRaisesRegex(ValueError, "differs"):
                load_predictor(root / "resumed", embeddings_dir=root / "other")


if __name__ == "__main__":
    unittest.main()
