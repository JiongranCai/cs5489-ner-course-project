# When Does a CRF Help?

This CS5489 project studies English named entity recognition on CoNLL-2003. It asks how much a model gains from valid BIO transitions and from learning transition scores in a linear-chain conditional random field (CRF). The experiments use exact entity boundaries and types to score predictions.

## Read the completed experiments

Open these notebooks in order to read the executed cells, results and interpretation. The experiment settings and training controls are in the notebooks.

| Notebook | What to look for |
|---|---|
| [01 · CoNLL-2003 data](notebooks/01_data.ipynb) | Prepare the three splits, verify their checksums and IOB2 annotations, and compare entity distributions. The first run retrieves missing files. |
| [02 · Classical CRF](notebooks/02_classical.ipynb) | Inspect features, run six configurations over three document-grouped folds, refit the selected model and examine its development errors. Each execution saves a model and metrics in a new subdirectory of `runs/classical-notebook/`. |
| [03 · Data budgets and neural decoders](notebooks/03_neural.ipynb) | Compare greedy Softmax, BIO-constrained Softmax and CRF over three paired seeds. Inspect 10%, 30% and 100% annotation budgets, the BERT transition learning-rate control and the longer BiLSTM training control. |
| [04 · Frozen features, PCA and clustering](notebooks/04_pca.ipynb) | Compare supervised heads at 768, 256 and 64 dimensions. Measure how much entity information remains after mapping words to 64 training-derived clusters. |
| [05 · Held-out evaluation and extraction](notebooks/05_evaluation.ipynb) | Read the locked test results, uncertainty of paired comparisons across articles, boundary and type errors, and a free-text extraction example with character offsets. |

The baseline reached **85.77% development entity F1** with word, shape and neighboring-token features. The notebook shows how the model was selected and which entity types it struggled with. The repository also includes the [trained model](runs/classical/model.crfsuite), [fold and development scores](runs/classical/results.json) and [data verification record](results/data_validation.json).

On the full training split, BERT reached **95.07%** mean development entity F1 with BIO-constrained Softmax and **95.30%** with a CRF. The mean paired gain from learning the CRF was **0.23 F1 points for BERT** and **1.52 for BiLSTM**. Both encoders gained on two of the three seeds. [Per-seed scores and analysis](notebooks/03_neural.ipynb)

For frozen BERT features, the development CRF gain was **11.16, 7.25 and 2.25 points** at 64, 256 and 768 dimensions respectively. Both supervised heads scored highest at full width. [PCA and clustering measurements](notebooks/04_pca.ipynb)

On the official **test split**, BIO-constrained BERT averaged **91.01% F1** and the matched-rate BERT-CRF averaged **91.22%**. The paired CRF gain was **+0.21 points** for BERT and **+1.40** for the five-epoch BiLSTM. The evaluation rules were committed in `a1478f6` before test scoring. Notebook 05 includes the article-bootstrap intervals and the two secondary sensitivity checks. [Locked specifications](results/final_protocol.json) · [Test scores](results/final_test.json)

For single-model inference, the development selection rule chose **BERT CRF (separate rate)**, seed **13**. This checkpoint scored **91.69%** test F1. Use its [run directory](runs/bert-crf-tlr1e3-p100-s13/) with the decoder specified in the protocol. Notebook 05 demonstrates extraction with character offsets.

## Run in JupyterLab

From the repository root, create an environment, register the kernel and open JupyterLab. Select **Python (CS5489 NER)**. Run Notebook 01 to prepare the data before reproducing the model experiments. Execute 03 before 05. The shipped checkpoints allow 03 and 04 to reuse completed fits. Save the notebook after execution to retain its outputs.

```bash
conda create --name cs5489-ner python=3.12 pip -y
conda activate cs5489-ner
python -m pip install -e .
python -m ipykernel install --sys-prefix --name cs5489-ner --display-name "Python (CS5489 NER)"
python -m jupyterlab
```

The [dependency list](requirements.txt) is shared by the notebooks and the [Python package](src/ner_project/). Notebook 01 stores the corpus locally in `data/raw/`. The train split is used for fitting and grouped cross-validation, the development split for model selection and error analysis, and the test split for final evaluation once configurations are fixed. The Reuters corpus terms apply to the source text. [Shared task paper](https://aclanthology.org/W03-0419/) · [Dataset card and terms](https://huggingface.co/datasets/eriktks/conll2003)

## Model handoff

For the classical model, keep `model.crfsuite` and `results.json` together. Notebook 02 shows how to reload this pair.

Neural run names record the encoder, head, percentage of training articles and seed. The main comparisons use `runs/{encoder}-{head}-p{10,30,100}-s{13,42,87}/`. The BERT separate-transition-rate runs use `bert-crf-tlr1e3-p100-s{seed}` (transition rate 0.001), and the 15-epoch BiLSTM extensions use `bilstm-{head}-long-p100-s{seed}`. Each directory contains the following files.

| Artifact | Use |
|---|---|
| `config.json` and `metrics.json` | Inspect the training settings, corpus fingerprints and epoch-by-epoch development scores. |
| `best.pt` | Run inference with the epoch selected by exact entity F1 on the development set. |
| `last.pt` | Resume at the next epoch with the latest model, optimizer, history and random states. |
| `encoder/` (BERT) | Reconstruct the encoder and tokenizer offline. Keep this directory with the weights. |

For training beyond the released experiment, copy the run before changing its target epoch. Notebook 03 uses `epochs` for the original BiLSTM budget, `bert_epochs` for BERT and `long_epochs` for the BiLSTM continuation. Keep the corpus and its sentence order fixed on resume. The locked test protocol identifies the original best weights by checksum. The recorded BERT runs use BF16 training on a compatible GPU. Their best weights can also be evaluated on CPU. To fit a fresh comparison, set `run_root` to an empty directory. The first fresh BERT fit downloads the pinned pretrained checkpoint.

The frozen-feature bundle in `runs/frozen-pca64/` stores a shared encoder, the two PCA projections, per-seed best and resumable probe states, and centroid and label-distribution tensors. Notebook 04 restores it independently. To continue the probes, increase their epoch target and retain the shared bundle.

Large weights and optimizer checkpoints use Git LFS. For an offline handoff, run `python scripts/handoff.py seal RUN_DIRECTORY`, copy the complete directory with the actual weight files, and run `python scripts/handoff.py verify RUN_DIRECTORY` on the copy. When cloning from a remote that hosts the LFS objects, install Git LFS and run `git lfs pull`.
