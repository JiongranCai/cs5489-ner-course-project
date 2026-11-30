"""Regression checks for CoNLL file boundaries and exact entity evaluation."""

import tempfile
import unittest
from pathlib import Path

from ner_project.classical import (cross_validate_token_classifier, fit_token_classifier, grouped_folds,
                                   load_classical, sentence_features, train_classical)
from ner_project.data import load_conll, tokenize_with_offsets
from ner_project.metrics import entity_spans, extract_entities, score_sequences


class ConllRegressionTests(unittest.TestCase):
    def test_document_boundaries_and_iob1_conversion(self):
        article = ("-DOCSTART- -X- O O\n\n"
                   "John NNP I-NP I-PER\nSmith NNP I-NP I-PER\n"
                   "Mary NNP I-NP B-PER\n\nParis I-LOC\n")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "train"
            path.write_text(article * 3)
            rows = load_conll(path)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["tokens"], ["John", "Smith", "Mary"])
        self.assertEqual(rows[0]["tags"], ["B-PER", "I-PER", "B-PER"])
        self.assertEqual(rows[0]["doc_id"], rows[1]["doc_id"])
        self.assertNotEqual(rows[1]["doc_id"], rows[2]["doc_id"])
        held_out = []
        for fit, held in grouped_folds(rows, folds=3):
            self.assertTrue({rows[i]["doc_id"] for i in fit}.isdisjoint(
                rows[i]["doc_id"] for i in held))
            held_out.extend(held)
        self.assertEqual(sorted(held_out), list(range(6)))

    def test_exact_match_and_invalid_i_convention(self):
        gold = [["B-PER", "I-PER", "B-PER", "O", "B-LOC"]]
        pred = [["I-PER", "I-PER", "B-PER", "O", "I-ORG"]]
        self.assertEqual(entity_spans(pred[0]), [(0, 2, "PER"), (2, 3, "PER"), (4, 5, "ORG")])
        result = score_sequences(gold, pred)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (2, 1, 1))
        self.assertEqual(result["f1"], 2 / 3)
        self.assertEqual(result["boundary_f1"], 1)
        self.assertEqual(result["invalid_i_count"], 2)
        self.assertEqual(result["per_type"]["LOC"]["recall"], 0)
        short = score_sequences([["B-ORG", "I-ORG"]], [["B-ORG", "O"]])
        self.assertEqual((short["tp"], short["fp"], short["fn"]), (0, 1, 1))

    def test_sentence_alignment_and_original_text_offsets(self):
        with self.assertRaises(ValueError):
            score_sequences([["O"]], [])
        with self.assertRaises(ValueError):
            score_sequences([["O"]], [[]])
        self.assertEqual(score_sequences([["O"]], [["O"]])["f1"], 0)
        text = "I study at City University  of Hong Kong."
        tokens, offsets = tokenize_with_offsets(text)
        tags = ["O"] * 3 + ["B-ORG"] + ["I-ORG"] * 4 + ["O"]
        self.assertEqual(tokens[-1], ".")
        self.assertEqual(extract_entities(text, offsets, tags),
                         [{"text": "City University  of Hong Kong", "label": "ORG", "start": 11, "end": 40}])

    def test_classical_run_publishes_model_and_report_once(self):
        rows = [{"tokens": ["John", "works"], "tags": ["B-PER", "O"], "doc_id": str(i)}
                for i in range(3)]
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "runs" / "tiny"
            options = dict(folds=2, feature_sets=["word"], c2_values=[0.1], max_iterations=5)
            result = train_classical(rows, rows, output, **options)
            self.assertEqual({p.name for p in output.iterdir()}, {"model.crfsuite", "results.json"})
            model = load_classical(output)
            pred = model.predict([r["tokens"] for r in rows])
            model.tagger.close()
            self.assertEqual(score_sequences([r["tags"] for r in rows], pred), result["dev_metrics"])
            previous = (output / "model.crfsuite").read_bytes()
            with self.assertRaises(FileExistsError):
                train_classical(rows, rows, output, **options)
            self.assertEqual((output / "model.crfsuite").read_bytes(), previous)

    def test_cluster_features_and_wider_window(self):
        clusters = {"sizes": [2, 4], "words": {"london": [1, 3], "0000": [0, 2]}}
        words = ["Fly", "to", "LONDON", "in", "1997"]
        rows = sentence_features(words, "clusters", clusters)
        self.assertEqual((rows[2]["c2"], rows[2]["c4"]), ("1", "3"))
        self.assertEqual(rows[4]["c4"], "2")  # digit-normalized lookup
        self.assertEqual(rows[0]["c2"], "none")
        self.assertEqual(rows[1]["next.c4"], "3")
        self.assertEqual(rows[2]["prev2.word"], "fly")
        self.assertEqual(rows[2]["word|next"], "london|in")
        self.assertNotIn("prev.c2", rows[0])
        context = sentence_features(words, "context")
        self.assertTrue(all(set(c) <= set(r) for c, r in zip(context, rows)))
        with self.assertRaises(ValueError):
            sentence_features(words, "clusters")

    def test_token_classifier_bio_decoding_is_legal(self):
        rows = [{"tokens": ["New", "York", "rose"], "tags": ["B-LOC", "I-LOC", "O"], "doc_id": "a"},
                {"tokens": ["York", "fell"], "tags": ["I-ORG", "O"], "doc_id": "b"},
                {"tokens": ["Paris", "rose"], "tags": ["B-LOC", "O"], "doc_id": "c"}]
        rows[1]["tags"] = ["B-ORG", "O"]
        model = fit_token_classifier(rows, "shape", 10.0)
        greedy = model.predict([["York", "rose"]], constrained=False)[0]
        bio = model.predict([["York", "rose"]], constrained=True)[0]
        self.assertEqual(len(greedy), 2)
        self.assertEqual(score_sequences([["O", "O"]], [bio])["invalid_i_count"], 0)
        self.assertEqual(model.predict([[]]), [[]])
        cv = cross_validate_token_classifier(rows, grouped_folds(rows, 3), "shape", [1.0])
        self.assertEqual(len(cv[0]["bio_fold_f1"]), 3)


if __name__ == "__main__":
    unittest.main()
