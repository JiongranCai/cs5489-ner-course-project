# When Does a CRF Help?

This CS5489 project studies English named entity recognition on CoNLL-2003. It asks how much a model gains from valid BIO transitions and from learning transition scores in a linear-chain conditional random field (CRF). The experiments use exact entity boundaries and types to score predictions.

## Read the completed experiments

Open these notebooks in order to read the executed cells, results and interpretation. The experiment settings and training controls are in the notebooks.

| Notebook | What to look for |
|---|---|
| [01 · CoNLL-2003 data](notebooks/01_data.ipynb) | Prepare the three splits, verify their checksums and IOB2 annotations, and compare entity distributions. The first run retrieves missing files. |
| [02 · Classical CRF](notebooks/02_classical.ipynb) | Inspect features, run six configurations over three document-grouped folds, refit the selected model and examine its development errors. Each execution saves a model and metrics in a new subdirectory of `runs/classical-notebook/`. |
| [03 · BiLSTM and BERT decoders](notebooks/03_neural.ipynb) | Compare greedy Softmax, the same Softmax with BIO-constrained decoding, and a learned CRF on both encoders. Read the paired F1 changes for seeds 13, 42 and 87 and the analysis of boundary errors. |

The baseline reached **85.77% development entity F1** with word, shape and neighboring-token features. The notebook shows how the model was selected and which entity types it struggled with. The repository also includes the [trained model](runs/classical/model.crfsuite), [fold and development scores](runs/classical/results.json) and [data verification record](results/data_validation.json).

On the full training split, BERT reached **95.07%** mean development entity F1 with BIO-constrained Softmax and **95.30%** with a CRF. The mean paired gain from learning the CRF was **0.23 F1 points for BERT** and **1.52 for BiLSTM**. Both encoders gained on two of the three seeds. [Per-seed scores and analysis](notebooks/03_neural.ipynb)

## Run in JupyterLab

From the repository root, create an environment, register the kernel and open JupyterLab. Select **Python (CS5489 NER)**. Run Notebook 01 to prepare the data before reproducing either model experiment. Save the notebook after execution to retain its outputs.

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
| [03 · Sample efficiency](notebooks/03_neural.ipynb) | Optionally repeat BERT training on nested subsets of training documents. |
| [04 · PCA](notebooks/04_pca.ipynb) | Fit PCA on frozen training representations and compare the two output heads before and after compression. |
| [05 · Evaluation and handoff](notebooks/05_evaluation.ipynb) | Load paired neural checkpoints, measure boundary and type errors, and inspect extracted mentions with character offsets. |

The reduced-data and PCA experiments are pending. Start with the development split when evaluating new checkpoints in Notebook 05.

## Model handoff

For the classical model, keep `model.crfsuite` and `results.json` together. Notebook 02 shows how to reload this pair.

The twelve neural run directories follow `runs/{encoder}-{head}-p100-s{seed}/`. The encoders are `bilstm` and `bert`, the heads are `softmax` and `crf`, and the seeds are 13, 42 and 87. Each directory contains the following files.

| Artifact | Use |
|---|---|
| `config.json` and `metrics.json` | Inspect the training settings, corpus fingerprints and epoch-by-epoch development scores. |
| `best.pt` | Run inference with the epoch selected by exact entity F1 on the development set. |
| `last.pt` | Resume at the next epoch with the latest model, optimizer, history and random states. |
| `encoder/` (BERT) | Reconstruct the encoder and tokenizer offline. Keep this directory with the weights. |

To continue training in Notebook 03, increase `epochs` for BiLSTM or `bert_epochs` for BERT and rerun with the same corpus and run directory. The recorded BERT runs use BF16 training on a compatible GPU. Their best weights can also be evaluated on CPU. To fit a fresh comparison, set `run_root` to an empty directory. The first fresh BERT fit downloads the pinned pretrained checkpoint.

BERT weights and optimizer checkpoints use Git LFS. For an offline handoff, run `python scripts/handoff.py seal RUN_DIRECTORY`, copy the complete directory with the actual weight files, and run `python scripts/handoff.py verify RUN_DIRECTORY` on the copy. When cloning from a remote that hosts the LFS objects, install Git LFS and run `git lfs pull`.
