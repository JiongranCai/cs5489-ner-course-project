# When Does a CRF Help?

This CS5489 course project compares word-level decoders for English named entity recognition on CoNLL-2003. For each encoder, BiLSTM or BERT, it compares independent token predictions, those same predictions decoded under BIO constraints, and a jointly trained linear-chain conditional random field (CRF). A feature-based CRF provides a baseline. Each extractor returns the entity text, its type, and its character offsets.

## Setup

From the repository root, create an environment and register the Jupyter kernel. The package installs its dependencies from [requirements.txt](requirements.txt).

```bash
conda create --name cs5489-ner python=3.12 pip -y
conda activate cs5489-ner
python -m pip install -e .
python -m ipykernel install --sys-prefix --name cs5489-ner --display-name "Python (CS5489 NER)"
python -m unittest discover -s tests -v
```

## Data

```bash
python scripts/prepare_conll.py
```

The preparation script retrieves the English splits, checks them, and places them under `data/raw/`. The files preserve the original Reuters article boundaries marked by `-DOCSTART-`. The reader uses the first column for words and the last for entity labels. It normalizes labels to IOB2 with `B-` and `I-` tags for PER, ORG, LOC, and MISC, plus `O` for tokens outside any entity. The Reuters corpus terms apply to the underlying text. [Shared task paper](https://aclanthology.org/W03-0419/) · [Dataset card and terms](https://huggingface.co/datasets/eriktks/conll2003)

| Split | Local file | Use |
|---|---|---|
| Train | `data/raw/train.conll` | Fit models and run document-grouped cross-validation |
| Development | `data/raw/dev.conll` | Report baseline performance, select neural checkpoints, and analyze errors |
| Test | `data/raw/test.conll` | Evaluate the final models after fixing all configurations |

The [data validation report](results/data_validation.json) records split sizes, tag counts, entity counts, and SHA-256 checksums. Run `python scripts/prepare_conll.py --check` to repeat the checks offline.

## Classical baseline

The baseline uses three-fold cross-validation within the training split to select the feature set and L2 regularization. Each fold keeps articles intact. Word, shape and neighboring-token features with L2 = 0.1 achieved the highest mean fold F1 (83.46%). After refitting on all training sentences, this model reached **85.77% development entity F1** (86.28% precision, 85.27% recall). A true positive requires an exact match of both entity boundaries and type. The test split is reserved for final evaluation. [Fold and development results](runs/classical/results.json)

```bash
ner-extract --run runs/classical --text "I study at City University of Hong Kong."
python -m ner_project.classical train --train data/raw/train.conll --dev data/raw/dev.conll --output runs/classical-reproduction
```

The trainer requires a fresh output directory. The run contains `model.crfsuite` and `results.json` with the selected settings, fold scores, and development metrics. An existing run can be loaded directly with `ner-extract`.

## Notebooks

Launch `python -m jupyterlab` and select the **Python (CS5489 NER)** kernel. The notebooks call the same implementation as the command-line tools in [src/ner_project](src/ner_project/).

| Notebook | Experiment |
|---|---|
| [01 · Data](notebooks/01_data.ipynb) | Inspect splits, document boundaries, label counts, and example spans. |
| [02 · Classical CRF](notebooks/02_classical.ipynb) | Compare lexical, word-shape, and neighboring-token features. |
| [03 · Neural models](notebooks/03_neural.ipynb) | Compare BiLSTM and BERT decoders across paired seeds and training-set sizes. |
| [04 · PCA](notebooks/04_pca.ipynb) | Fit PCA on training representations and compare frozen BERT features before and after compression. |
| [05 · Evaluation](notebooks/05_evaluation.ipynb) | Compare entity and boundary F1, inspect errors, and extract mentions from a new sentence. |

## Checkpoints and handoff

To train BERT from the command line, use the supplied [experiment configuration](configs/bert-base-crf.json). The first run loads the specified pretrained encoder. For offline training, set `model_name` to a local model directory.

```bash
ner-train --config configs/bert-base-crf.json --device auto --run runs/bert-base-crf
ner-train --resume --run runs/bert-base-crf --epochs 8
ner-extract --run runs/bert-base-crf --text "I study at City University of Hong Kong."
```

`best.pt` holds the weights selected by development entity F1. `last.pt` stores the most recent complete epoch, model and optimizer states, random state, history, and data fingerprints. Resuming to `--epochs 8` continues to eight total epochs using the same training and development records. Keep the BERT tokenizer and configuration in `encoder/` alongside the checkpoints. Inference returns zero-based character offsets with an exclusive end.

Git includes the trained classical baseline and its validation results. To hand off another trained model, share its complete run directory with the associated Git revision. Seal the completed directory before transfer and verify it on receipt.

```bash
python scripts/handoff.py seal runs/classical
python scripts/handoff.py verify runs/classical
```
