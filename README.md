# When Does a CRF Help?

This CS5489 project studies English named entity recognition on CoNLL-2003. It asks how much a model gains from valid BIO transitions and from learning transition scores in a linear-chain conditional random field (CRF). The experiments use exact entity boundaries and types to score predictions.

## Read the completed experiments

The first two notebooks contain the executed cells, results and interpretation. Open them in order to read the reports. To reproduce the experiments, run all cells in each notebook using the project kernel.

| Notebook | What to look for |
|---|---|
| [01 · CoNLL-2003 data](notebooks/01_data.ipynb) | Prepare the three splits, verify their checksums and IOB2 annotations, and compare entity distributions. The first run retrieves missing files. |
| [02 · Classical CRF](notebooks/02_classical.ipynb) | Inspect features, run six configurations over three document-grouped folds, refit the selected model and examine its development errors. Each execution saves a model and metrics in a new subdirectory of `runs/classical-notebook/`. |

The baseline reached **85.77% development entity F1** with word, shape and neighboring-token features. The notebook shows how the model was selected and which entity types it struggled with. The repository also includes the [trained model](runs/classical/model.crfsuite), [fold and development scores](runs/classical/results.json) and [data verification record](results/data_validation.json).

## Run in JupyterLab

From the repository root, create an environment, register the kernel and open JupyterLab. Select **Python (CS5489 NER)** and use **Restart Kernel and Run All Cells** in Notebook 01, then Notebook 02. Save each notebook after execution to retain its outputs.

```bash
conda create --name cs5489-ner python=3.12 pip -y
conda activate cs5489-ner
python -m pip install -e .
python -m ipykernel install --sys-prefix --name cs5489-ner --display-name "Python (CS5489 NER)"
python -m jupyterlab
```

The [dependency list](requirements.txt) is shared by the notebooks and the [Python package](src/ner_project/). Notebook 01 stores the corpus locally in `data/raw/`. The train split is used for fitting and grouped cross-validation, the development split for model selection and error analysis, and the test split for final evaluation once configurations are fixed. The Reuters corpus terms apply to the source text. [Shared task paper](https://aclanthology.org/W03-0419/) · [Dataset card and terms](https://huggingface.co/datasets/eriktks/conll2003)

## Further experiments

| Notebook | Experiment |
|---|---|
| [03 · Neural models](notebooks/03_neural.ipynb) | Train BiLSTM and BERT with Softmax and CRF heads. Compare greedy and constrained decoding for the same Softmax weights and vary the amount of labeled training data. |
| [04 · PCA](notebooks/04_pca.ipynb) | Fit PCA on frozen training representations and compare the two output heads before and after compression. |
| [05 · Evaluation and handoff](notebooks/05_evaluation.ipynb) | Load paired neural checkpoints, measure boundary and type errors, and inspect extracted mentions with character offsets. |

Notebooks 03 and 04 expose training controls in their configuration cells. Their formal experiments are pending. Start with the development split when evaluating new checkpoints in Notebook 05.

## Model handoff

For the classical model, keep `model.crfsuite` and `results.json` together. Notebook 02 shows how to reload and use this pair. For a neural run, `best.pt` holds the weights selected on development F1 and `last.pt` stores the optimizer, epoch, random state and data fingerprints for resuming training. Keep the BERT tokenizer and configuration in the run's `encoder/` directory. The project provides [an artifact checksum tool](scripts/handoff.py) for verifying a transferred run.
