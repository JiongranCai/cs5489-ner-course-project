"""Feature-based taggers with document-grouped training-only CV.

A linear-chain CRF (CRFsuite) and a token-level multinomial logistic regression
share the same handcrafted features. Optional word-cluster features come from
K-means over GloVe vectors, an unsupervised word representation.
"""

import errno
import json
import re
import statistics
import tempfile
from pathlib import Path

from .data import LABELS
from .metrics import score_sequences


FEATURE_SETS = ("word", "shape", "context", "window", "clusters")


def _shape(word):
    pattern = "".join(
        "X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c
        for c in word
    )
    return re.sub(r"(.)\1+", r"\1", pattern)


def cluster_ids(word, clusters):
    """Cluster labels of a word at each granularity, using the GloVe lookup rules."""
    from .neural import glove_key

    key = glove_key(word, clusters["words"])
    return clusters["words"][key] if key is not None else None


def sentence_features(tokens, features, clusters=None):
    """Nested representations: word identity, spelling, neighbors, a wider window, clusters."""
    if features not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {features!r}")
    level = FEATURE_SETS.index(features)
    if level == 4 and clusters is None:
        raise ValueError("The clusters feature set needs a word-cluster table")
    lower = [w.lower() for w in tokens]
    shapes = [_shape(w) for w in tokens]
    groups = [cluster_ids(w, clusters) for w in tokens] if level == 4 else None
    result = []
    for i, word in enumerate(tokens):
        row = {"bias": 1.0, "word": lower[i]}
        if level >= 1:
            row.update({
                "shape": shapes[i], "title": word.istitle(), "upper": word.isupper(),
                "digit": word.isdigit(), "hyphen": "-" in word,
                "prefix2": lower[i][:2], "suffix2": lower[i][-2:], "suffix3": lower[i][-3:],
            })
        if level >= 2:
            if i:
                row["prev.word"] = lower[i - 1]
                row["prev.shape"] = shapes[i - 1]
            else:
                row["BOS"] = True
            if i + 1 < len(tokens):
                row["next.word"] = lower[i + 1]
                row["next.shape"] = shapes[i + 1]
            else:
                row["EOS"] = True
        if level >= 3:
            row.update({"prefix1": lower[i][:1], "prefix3": lower[i][:3], "prefix4": lower[i][:4],
                        "suffix1": lower[i][-1:], "suffix4": lower[i][-4:]})
            if i:
                row["prev|word"] = f"{lower[i - 1]}|{lower[i]}"
            if i + 1 < len(tokens):
                row["word|next"] = f"{lower[i]}|{lower[i + 1]}"
            if i > 1:
                row["prev2.word"] = lower[i - 2]
                row["prev2.shape"] = shapes[i - 2]
            if i + 2 < len(tokens):
                row["next2.word"] = lower[i + 2]
                row["next2.shape"] = shapes[i + 2]
        if level >= 4:
            for offset, name in ((-1, "prev."), (0, ""), (1, "next.")):
                j = i + offset
                if 0 <= j < len(tokens):
                    ids = groups[j]
                    for size, cid in zip(clusters["sizes"], ids or [None] * len(clusters["sizes"])):
                        row[f"{name}c{size}"] = "none" if cid is None else str(cid)
        result.append(row)
    return result


def fit_word_clusters(words, matrix, sizes=(64, 256, 1024), top=100_000, seed=0):
    """K-means over the unit-normalized vectors of the most frequent GloVe words.

    GloVe lists words by corpus frequency, so the first ``top`` rows are the most
    frequent. The table uses no NER labels and no CoNLL text.
    """
    import numpy as np
    from sklearn.cluster import MiniBatchKMeans

    vectors = matrix[:top] / np.linalg.norm(matrix[:top], axis=1, keepdims=True)
    labels = []
    for size in sizes:
        km = MiniBatchKMeans(n_clusters=size, random_state=seed, n_init=3, batch_size=4096)
        labels.append(km.fit_predict(vectors).tolist())
    return {"sizes": list(sizes), "top": top, "seed": seed,
            "words": {w: [int(column[i]) for column in labels] for i, w in enumerate(words[:top])}}


def grouped_folds(records, folds=3):
    """Return lists of train and held-out sentence indices grouped by document."""
    from sklearn.model_selection import GroupKFold

    groups = [s["doc_id"] for s in records]
    if not 2 <= folds <= len(set(groups)):
        raise ValueError(f"{folds}-fold CV requires at least {folds} distinct documents and folds >= 2; "
                         "use a train file with -DOCSTART- document boundaries")
    return list(GroupKFold(n_splits=folds).split(groups, groups=groups))


class ClassicalModel:
    def __init__(self, path, features, clusters=None):
        import pycrfsuite

        self.features = features
        self.clusters = clusters
        self.tagger = pycrfsuite.Tagger()
        self.tagger.open(str(path))

    def predict(self, sentences):
        """Tag a batch of tokenized sentences."""
        return [
            self.tagger.tag(sentence_features(tokens, self.features, self.clusters)) if tokens else []
            for tokens in sentences
        ]


def _fit(records, path, features, c2, max_iterations, clusters=None):
    import pycrfsuite

    trainer = pycrfsuite.Trainer(verbose=False)
    trainer.select("lbfgs", "crf1d")
    trainer.set_params({
        "c1": 0.0, "c2": c2, "max_iterations": max_iterations,
        "feature.possible_transitions": True,
    })
    for record in records:
        trainer.append(sentence_features(record["tokens"], features, clusters), record["tags"])
    trainer.train(str(path))
    return ClassicalModel(path, features, clusters)


def _evaluate(model, records):
    predicted = model.predict([s["tokens"] for s in records])
    return score_sequences([s["tags"] for s in records], predicted)


def _require_new_run(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Classical output already exists: {output}. Choose a new run directory.")


def _crf_fold(task):
    train, fit_ids, held_ids, features, c2, max_iterations, clusters = task
    with tempfile.TemporaryDirectory() as tmpdir:
        model = _fit([train[i] for i in fit_ids], Path(tmpdir) / "fold.crfsuite",
                     features, c2, max_iterations, clusters)
        try:
            return _evaluate(model, [train[i] for i in held_ids])["f1"]
        finally:
            model.tagger.close()


def _map(function, tasks, workers):
    if workers <= 1:
        return [function(task) for task in tasks]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(function, tasks))


def cross_validate_grid(train, splits, grid, *, max_iterations=75, clusters=None, workers=1):
    """Cross-validate every (feature set, c2) pair, fitting folds in parallel processes."""
    for features, c2 in grid:
        if features not in FEATURE_SETS or c2 < 0 or max_iterations < 1:
            raise ValueError("Choose a valid feature set, nonnegative c2 and a positive iteration count")
    tasks = [(train, fit_ids, held_ids, features, c2, max_iterations,
              clusters if features == "clusters" else None)
             for features, c2 in grid for fit_ids, held_ids in splits]
    scores = iter(_map(_crf_fold, tasks, workers))
    results = []
    for features, c2 in grid:
        fold_f1 = [next(scores) for _ in splits]
        results.append({"features": features, "c2": c2, "fold_f1": fold_f1,
                        "mean_f1": statistics.mean(fold_f1), "std_f1": statistics.stdev(fold_f1)})
    return results


def refit_classical(train, dev, output, cv_results, *, max_iterations=75, clusters=None):
    """Refit the highest mean-CV-F1 setting and publish the model and development scores."""
    if not train or not dev or not cv_results:
        raise ValueError("Provide training and development sentences and completed CV results")
    best = max(cv_results, key=lambda row: row["mean_f1"])
    config = {"features": best["features"], "c2": best["c2"], "max_iterations": max_iterations}
    uses_clusters = best["features"] == "clusters"
    output = Path(output)
    _require_new_run(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmpdir:
        staged = Path(tmpdir) / "run"
        staged.mkdir()
        model_file = staged / "model.crfsuite"
        model = _fit(train, model_file, **config, clusters=clusters if uses_clusters else None)
        try:
            dev_metrics = _evaluate(model, dev)
        finally:
            model.tagger.close()
        if uses_clusters:
            (staged / "clusters.json").write_text(json.dumps(clusters, ensure_ascii=False), encoding="utf-8")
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


def train_classical(train, dev, output, folds=3, feature_sets=FEATURE_SETS[:3],
                    c2_values=(0.1, 1.0), max_iterations=75, clusters=None, workers=1):
    """Run the full train-only grid search, then refit and evaluate the selected model."""
    if not train or not dev:
        raise ValueError("Training and development data must both contain sentences")
    if not feature_sets or any(f not in FEATURE_SETS for f in feature_sets):
        raise ValueError(f"Select a nonempty subset of {FEATURE_SETS}")
    if not c2_values or any(c < 0 for c in c2_values) or max_iterations <= 0:
        raise ValueError("Choose nonnegative c2 values and a positive iteration count")
    _require_new_run(Path(output))
    splits = grouped_folds(train, folds)
    grid = [(features, c2) for features in feature_sets for c2 in c2_values]
    results = cross_validate_grid(train, splits, grid, max_iterations=max_iterations,
                                  clusters=clusters, workers=workers)
    return refit_classical(train, dev, output, results, max_iterations=max_iterations, clusters=clusters)


def load_classical(output):
    output = Path(output)
    config = json.loads((output / "results.json").read_text(encoding="utf-8"))["best_config"]
    clusters_file = output / "clusters.json"
    clusters = json.loads(clusters_file.read_text(encoding="utf-8")) if clusters_file.is_file() else None
    return ClassicalModel(output / "model.crfsuite", config["features"], clusters)


# Token-level logistic regression on the same features -------------------------------

class TokenClassifier:
    """Multinomial logistic regression over one word at a time.

    Greedy decoding takes each word's most probable tag. BIO decoding runs Viterbi
    over the log-probabilities with only the IOB2 legality constraints, so the two
    decoders share one fitted model, as the neural Softmax heads do.
    """

    def __init__(self, vectorizer, model, features, clusters=None):
        self.vectorizer, self.model = vectorizer, model
        self.features, self.clusters = features, clusters

    def log_probabilities(self, sentences):
        import numpy as np

        rows = [f for tokens in sentences for f in sentence_features(tokens, self.features, self.clusters)]
        # Map sklearn's sorted classes to LABELS order; tags absent from training get probability zero.
        columns = [LABELS.index(tag) for tag in self.model.classes_]
        scores = np.full((len(rows), len(LABELS)), -np.inf)
        if rows:
            scores[:, columns] = self.model.predict_log_proba(self.vectorizer.transform(rows))
        result, start = [], 0
        for tokens in sentences:
            result.append(scores[start:start + len(tokens)])
            start += len(tokens)
        return result

    def predict(self, sentences, constrained=True):
        import torch

        from .decoding import BIOHead

        head = BIOHead(LABELS)
        predictions = []
        for scores in self.log_probabilities(sentences):
            if not len(scores):
                predictions.append([])
                continue
            logits = torch.from_numpy(scores).float()[None]
            mask = torch.ones(logits.shape[:2], dtype=torch.bool)
            path = head.decode(logits, mask, constrained=constrained)[0]
            predictions.append([LABELS[i] for i in path])
        return predictions


def fit_token_classifier(records, features, C, *, clusters=None, max_iter=300):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    rows = [f for r in records for f in sentence_features(r["tokens"], features, clusters)]
    labels = [tag for r in records for tag in r["tags"]]
    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform(rows)
    model = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
    model.fit(x, labels)
    return TokenClassifier(vectorizer, model, features, clusters)


def _logreg_fold(task):
    train, fit_ids, held_ids, features, C, clusters = task
    model = fit_token_classifier([train[i] for i in fit_ids], features, C, clusters=clusters)
    held = [train[i] for i in held_ids]
    gold = [r["tags"] for r in held]
    words = [r["tokens"] for r in held]
    return {decoder: score_sequences(gold, model.predict(words, constrained=constrained))["f1"]
            for decoder, constrained in (("greedy", False), ("bio", True))}


def cross_validate_token_classifier(train, splits, features, c_values, *, clusters=None, workers=1):
    """Grouped CV over the inverse regularization strength C, scored with both decoders."""
    tasks = [(train, fit_ids, held_ids, features, C, clusters if features == "clusters" else None)
             for C in c_values for fit_ids, held_ids in splits]
    folds = iter(_map(_logreg_fold, tasks, workers))
    results = []
    for C in c_values:
        scores = [next(folds) for _ in splits]
        results.append({"C": C, "features": features,
                        **{f"{d}_fold_f1": [s[d] for s in scores] for d in ("greedy", "bio")},
                        **{f"{d}_mean_f1": statistics.mean(s[d] for s in scores) for d in ("greedy", "bio")}})
    return results
