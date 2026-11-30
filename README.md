# When Does a CRF Help?

A CS5489 project on English named entity recognition with CoNLL-2003. It asks how much a tagger gains from decoding only valid BIO sequences and from learning transition scores in a linear-chain CRF, for three encoders: handcrafted features, a character-aware BiLSTM with GloVe vectors, and fine-tuned BERT. Every score uses exact entity boundaries and types.

## Notebooks

The executed notebooks are the report. Each runs its experiments and interprets the results.

| Notebook | Contents |
|---|---|
| [01 · Data](notebooks/01_data.ipynb) | Download and verify the three splits; label and mention-length statistics. |
| [02 · Classical models](notebooks/02_classical.ipynb) | CRF with five nested feature sets, including K-means clusters of GloVe vectors, chosen by document-grouped cross-validation; per-word logistic regression on the same features; error analysis. |
| [03 · Neural encoders](notebooks/03_neural.ipynb) | Unknown-word handling and a representation ablation for the BiLSTM; greedy, BIO-constrained and CRF decoding for the BiLSTM and BERT over five seeds; data budgets; a transition learning-rate check. |
| [04 · PCA and clustering](notebooks/04_pca.ipynb) | Linear probes on frozen BERT vectors at 768, 256 and 64 PCA dimensions; variance, PCA and t-SNE views; K-means labelling. |
| [05 · Test evaluation](notebooks/05_evaluation.ipynb) | Pre-registered test protocol, bootstrap intervals over articles, error breakdown, comparison with published results, extraction from free text. |

## Main results

Mean entity F1 on the official test split (five seeds for the neural models):

| System | Greedy | BIO-constrained | CRF |
|---|---|---|---|
| Handcrafted features (logistic regression / CRFsuite) | 83.81 | 86.04 | 87.23 |
| BiLSTM with characters and GloVe | 88.90 | 89.89 | 90.39 |
| BERT-base, fine-tuned | 90.54 | 91.02 | 91.25 |

* **Valid BIO decoding always helps:** +2.22, +0.99 and +0.48 points for the three encoders, with every article-bootstrap interval above zero.
* **Learned transitions help less as the encoder captures more context:** +1.20 points over BIO-decoded logistic regression on the same features, +0.50 for the BiLSTM and +0.23 for BERT, whose interval includes zero. On frozen BERT vectors a CRF adds +1.35 development points, and +9.6 when the vectors are compressed to 64 PCA dimensions.
* **Representations matter more than the decoder:** characters and GloVe add about six development points to the BiLSTM, mostly on mentions with words unseen in training (36% of test mentions).

## Layout

```
notebooks/          executed experiments (01–05)
src/ner_project/    data loading, metrics, models and training code used by the notebooks
tests/              unit tests (python -m unittest discover -s tests)
results/            corpus checksums and test protocol written by the notebooks (not tracked)
data/               downloaded corpus and GloVe cache (not tracked)
runs/               model checkpoints written by the notebooks (not tracked)
```

## Reproduce

All reported numbers are stored in the notebook outputs, so reading them requires no setup. Checkpoints are not distributed; re-executing the notebooks retrains every model, which takes several hours on a single consumer GPU.

```bash
conda create --name cs5489-ner python=3.12 pip -y
conda activate cs5489-ner
python -m pip install -e .
python -m ipykernel install --sys-prefix --name cs5489-ner --display-name "Python (CS5489 NER)"
python -m jupyterlab
```

Run the notebooks in order with the **Python (CS5489 NER)** kernel. Completed runs in `runs/` are reused and interrupted runs resume. Notebook 05 checks each checkpoint against the SHA-256 recorded in `results/final_protocol_v2.json`, so retrained models are evaluated only after that protocol and `results/final_test_v2.json` are removed and a new evaluation is registered.

After training, `ner-extract --run runs/<run> --text "..."` prints the entities in a sentence with character offsets.

## Data

[CoNLL-2003 shared task](https://aclanthology.org/W03-0419/) · [dataset card and terms](https://huggingface.co/datasets/eriktks/conll2003) · [GloVe](https://nlp.stanford.edu/projects/glove/). The Reuters corpus terms apply to the source text.
