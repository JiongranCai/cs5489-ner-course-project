"""Offline regression checks for rerunning notebooks and transferring NER checkpoints."""

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from ner_project.training import TrainConfig, load_predictor, train


class TestCheckpointHandoff(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
