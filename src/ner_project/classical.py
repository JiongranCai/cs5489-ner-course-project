"""Feature-based linear-chain CRF with document-grouped training-only CV.

    python -m ner_project.classical train --train eng.train --dev eng.testa --output runs/crf
    python -m ner_project.classical evaluate --model runs/crf --data eng.testb
    python -m ner_project.classical predict --model runs/crf --text "Alice visited London."
"""

import argparse
import errno
import json
import re
import statistics
import tempfile
from pathlib import Path

from .data import load_conll, tokenize_with_offsets
from .metrics import extract_entities, score_sequences


FEATURE_SETS = ("word", "shape", "context")


def _shape(word):
    pattern = "".join(
        "X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c
        for c in word
    )
    return re.sub(r"(.)\1+", r"\1", pattern)


def sentence_features(tokens, features):
    """Nested representations: lowercase identity, morphology, then neighbors."""
    if features not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {features!r}")
    result = []
    for i, word in enumerate(tokens):
        lower = word.lower()
        row = {"bias": 1.0, "word": lower}
        if features in ("shape", "context"):
            row.update({
                "shape": _shape(word), "title": word.istitle(), "upper": word.isupper(),
                "digit": word.isdigit(), "hyphen": "-" in word,
                "prefix2": lower[:2], "suffix2": lower[-2:], "suffix3": lower[-3:],
            })
        if features == "context":
            if i:
                row["prev.word"] = tokens[i - 1].lower()
                row["prev.shape"] = _shape(tokens[i - 1])
            else:
                row["BOS"] = True
            if i + 1 < len(tokens):
                row["next.word"] = tokens[i + 1].lower()
                row["next.shape"] = _shape(tokens[i + 1])
            else:
                row["EOS"] = True
        result.append(row)
    return result


def grouped_folds(records, folds=3):
    """Return lists of train and held-out sentence indices grouped by document."""
    from sklearn.model_selection import GroupKFold

    groups = [s["doc_id"] for s in records]
    if not 2 <= folds <= len(set(groups)):
        raise ValueError(f"{folds}-fold CV requires at least {folds} distinct documents and folds >= 2; "
                         "use a train file with -DOCSTART- document boundaries")
    return list(GroupKFold(n_splits=folds).split(groups, groups=groups))


class ClassicalModel:
    def __init__(self, path, features):
        import pycrfsuite

        self.features = features
        self.tagger = pycrfsuite.Tagger()
        self.tagger.open(str(path))

    def predict(self, sentences):
        """Tag a batch of tokenized sentences."""
        return [
            self.tagger.tag(sentence_features(tokens, self.features)) if tokens else []
            for tokens in sentences
        ]


def _fit(records, path, features, c2, max_iterations):
    import pycrfsuite

    trainer = pycrfsuite.Trainer(verbose=False)
    trainer.select("lbfgs", "crf1d")
    trainer.set_params({
        "c1": 0.0, "c2": c2, "max_iterations": max_iterations,
        "feature.possible_transitions": True,
    })
    for record in records:
        trainer.append(sentence_features(record["tokens"], features), record["tags"])
    trainer.train(str(path))
    return ClassicalModel(path, features)


def _evaluate(model, records):
    predicted = model.predict([s["tokens"] for s in records])
    return score_sequences([s["tags"] for s in records], predicted)


def _require_new_run(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Classical output already exists: {output}. Choose a new run directory.")


def cross_validate_classical(train, splits, *, features, c2, max_iterations=75):
    """Fit one configuration on each supplied training fold and score its held-out articles."""
    if features not in FEATURE_SETS or c2 < 0 or max_iterations < 1:
        raise ValueError("Choose a valid feature set, nonnegative c2 and a positive iteration count")
    fold_f1 = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for fit_ids, held_ids in splits:
            model = _fit([train[i] for i in fit_ids], Path(tmpdir) / "fold.crfsuite",
                         features, c2, max_iterations)
            try:
                fold_f1.append(_evaluate(model, [train[i] for i in held_ids])["f1"])
            finally:
                model.tagger.close()
    return {"features": features, "c2": c2, "fold_f1": fold_f1,
            "mean_f1": statistics.mean(fold_f1), "std_f1": statistics.stdev(fold_f1)}


def refit_classical(train, dev, output, cv_results, *, max_iterations=75):
    """Refit the highest mean-CV-F1 setting and publish the model and development scores."""
    if not train or not dev or not cv_results:
        raise ValueError("Provide training and development sentences and completed CV results")
    best = max(cv_results, key=lambda row: row["mean_f1"])
    config = {"features": best["features"], "c2": best["c2"], "max_iterations": max_iterations}
    output = Path(output)
    _require_new_run(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmpdir:
        staged = Path(tmpdir) / "run"
        staged.mkdir()
        model_file = staged / "model.crfsuite"
        model = _fit(train, model_file, **config)
        try:
            dev_metrics = _evaluate(model, dev)
        finally:
            model.tagger.close()
        report = {"best_config": config, "cv_results": cv_results, "dev_metrics": dev_metrics}
        report_file = staged / "results.json"
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _require_new_run(output)
        try:
            staged.rename(output)
        except OSError as exc:
            # A competing trainer can publish between the existence check and rename.
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(f"Another run already published to {output}") from exc
            raise
    return report


def train_classical(train, dev, output, folds=3, feature_sets=FEATURE_SETS,
                    c2_values=(0.1, 1.0), max_iterations=75):
    """Run the full train-only grid search, then refit and evaluate the selected model."""
    if not train or not dev:
        raise ValueError("Training and development data must both contain sentences")
    if not feature_sets or any(f not in FEATURE_SETS for f in feature_sets):
        raise ValueError(f"Select a nonempty subset of {FEATURE_SETS}")
    if not c2_values or any(c < 0 for c in c2_values) or max_iterations <= 0:
        raise ValueError("Choose nonnegative c2 values and a positive iteration count")
    _require_new_run(Path(output))
    splits = grouped_folds(train, folds)
    results = [cross_validate_classical(train, splits, features=features, c2=c2,
                                        max_iterations=max_iterations)
               for features in feature_sets for c2 in c2_values]
    return refit_classical(train, dev, output, results, max_iterations=max_iterations)


def load_classical(output):
    output = Path(output)
    config = json.loads((output / "results.json").read_text(encoding="utf-8"))["best_config"]
    return ClassicalModel(output / "model.crfsuite", config["features"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser("train")
    train.add_argument("--train", required=True)
    train.add_argument("--dev", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--folds", type=int, default=3)
    train.add_argument("--features", nargs="+", choices=FEATURE_SETS, default=FEATURE_SETS)
    train.add_argument("--c2", type=float, nargs="+", default=[0.1, 1.0])
    train.add_argument("--max-iterations", type=int, default=75)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--data", required=True)
    predict = sub.add_parser("predict")
    predict.add_argument("--model", required=True)
    predict.add_argument("--text", required=True)
    args = parser.parse_args()
    if args.action == "train":
        result = train_classical(load_conll(args.train), load_conll(args.dev), args.output,
                                 args.folds, args.features, args.c2, args.max_iterations)
    elif args.action == "evaluate":
        result = _evaluate(load_classical(args.model), load_conll(args.data))
    else:
        tokens, offsets = tokenize_with_offsets(args.text)
        tags = load_classical(args.model).predict([tokens])[0]
        result = extract_entities(args.text, offsets, tags)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
