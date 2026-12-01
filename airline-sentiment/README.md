# Sentiment Analysis of Airline Customer Feedback on Twitter

Code base for the research paper *"Sentiment Analysis of Airline Customer Feedback on Twitter: A Comparison
of Lexicon, Classical Machine-Learning and Neural Approaches"*.

The project classifies tweets addressed to six US airlines as **negative, neutral or positive**, compares
seven approaches (VADER lexicon, Multinomial Naive Bayes, Logistic Regression, Linear SVM, GloVe-average
Logistic Regression, BiLSTM RNN, Transformer encoder) and turns the results into business insights.
**One command (`python run_all.py`) regenerates every number, table and figure in the paper.**

---

## 1. Quick start (TL;DR)

```bash
# 1) create an isolated environment (Python 3.10–3.13)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2) install dependencies
pip install -r requirements.txt

# 3) download the NLTK resources used for stop words, lemmatisation and VADER
python -c "import nltk; [nltk.download(p) for p in ['stopwords','wordnet','omw-1.4','averaged_perceptron_tagger_eng','vader_lexicon']]"

# 4) run the full analysis (~30-40 min on a 2-core laptop CPU, no GPU needed)
python run_all.py
```

All commands are run **from the project root** (the folder containing this README).
Results appear in `results/tables/` and `results/figures/`.

---

## 2. Project structure

```
airline-sentiment/
├── README.md                        <- this file
├── requirements.txt                 <- Python dependencies
├── run_all.py                       <- reproduces the entire study end-to-end
├── data/
│   ├── Tweets.csv                   <- dataset (Kaggle: Twitter US Airline Sentiment)
│   ├── splits/                      <- train/val/test CSVs (created by the pipeline)
│   └── embeddings/                  <- GloVe-Twitter file (downloaded automatically)
├── src/
│   ├── config.py                    <- paths, seeds, labels, split sizes, plot style
│   ├── data_loader.py               <- load, de-duplicate, stratified 70/15/15 split
│   ├── eda.py                       <- summary statistics + Figures 1-5
│   ├── preprocess.py                <- text cleaning: classical & neural pipelines
│   ├── features.py                  <- TF-IDF builders, GloVe loading, embedding features
│   ├── feature_space.py             <- t-SNE visualisation of the feature spaces (Figure 6)
│   ├── train_classical.py           <- preprocessing ablation + grid-searched NB / LR / SVM / VADER
│   ├── models_nn.py                 <- PyTorch BiLSTM and Transformer architectures
│   ├── train_neural.py              <- neural training loop, early stopping, seed robustness
│   ├── evaluate.py                  <- test metrics, CIs, McNemar, confusion matrices, ROC, insights
│   └── optional_finetune_pretrained.py  <- OPTIONAL DistilRoBERTa fine-tuning (needs internet/GPU)
├── notebooks/
│   └── airline_sentiment_analysis.ipynb <- narrated walkthrough with all outputs
└── results/
    ├── figures/                     <- fig1 ... fig13 (PNG, used in the paper)
    ├── tables/                      <- CSV/JSON tables (every number in the paper)
    └── models/                      <- fitted models + saved test-set predictions
```

---

## 3. Setup in detail

### 3.1 Python and packages
* Tested with **Python 3.13** on Linux (CPU only). Any Python 3.10+ should work.
* `pip install -r requirements.txt` installs everything. PyTorch installs the CPU build by default on
  most platforms; a GPU is **not** required.

### 3.2 NLTK data (one-off)
```bash
python -c "import nltk; [nltk.download(p) for p in ['stopwords','wordnet','omw-1.4','averaged_perceptron_tagger_eng','vader_lexicon']]"
```
*Behind a corporate/university proxy?* Recent NLTK versions refuse proxied downloads by default. If you see
`Security Violation ... refusing a proxied fetch`, run the same command with
`NLTK_ALLOW_PROXIED_URLOPEN=1` set in the environment (only if you trust the proxy).

### 3.3 Dataset
`data/Tweets.csv` is included. It is the public **Twitter US Airline Sentiment** dataset
(Crowdflower/Figure Eight, 2015; Kaggle: <https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment>,
licence CC BY-NC-SA 4.0). If the file is missing, download `Tweets.csv` from Kaggle into `data/`.
(The Kaggle archive also contains `database.sqlite` with the same tweets; it is not needed.)

### 3.4 Pre-trained word embeddings (automatic)
The neural models and the GloVe baseline use **GloVe-Twitter-100** (Pennington et al., 2014).
On the first run the pipeline downloads it (~390 MB) from
`https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-twitter-100/glove-twitter-100.gz`
to `data/embeddings/glove-twitter-100.gz`. Without internet, download that file manually and place it there.
A small filtered cache (`glove_subset.npz`) is written after the first read so later runs are fast.

---

## 4. Running the analysis

### 4.1 Everything at once
```bash
python run_all.py                  # full pipeline
python run_all.py --skip-neural    # classical models only (~6 min); evaluation then re-uses
                                   # previously saved neural predictions in results/models/
```

### 4.2 Stage by stage (same result)
```bash
python -m src.data_loader       # 1. de-duplicate + split          -> data/splits/
python -m src.eda               # 2. summary stats, Figures 1-5    -> results/
python -m src.train_classical   # 3. ablation + classical models   (~4 min)
python -m src.feature_space     #    Figure 6 (t-SNE)              (~1 min)
python -m src.train_neural      # 4. BiLSTM + Transformer          (~25-30 min on CPU)
python -m src.evaluate          # 5. metrics, figures 7-13, insight tables (~1 min)
```

### 4.3 Notebook
```bash
jupyter notebook notebooks/airline_sentiment_analysis.ipynb
```
The notebook narrates each step and displays every table and figure. At the top, `RUN_TRAINING = False`
re-uses the models saved by `run_all.py` (fast); set it to `True` to retrain everything inside the notebook.
The notebook ships already executed, so its outputs can be read without running anything.

### 4.4 Optional: pre-trained Transformer (not part of the paper's results)
```bash
pip install transformers
python -m src.optional_finetune_pretrained                 # DistilRoBERTa, 3 epochs
python -m src.optional_finetune_pretrained --smoke-test    # offline code check, random weights
```
Requires access to huggingface.co (and ideally a GPU). It uses the same splits, so its score in
`results/tables/pretrained_transformer_metrics.json` is directly comparable to the paper's Table 6.

---

## 5. What each output is (map to the paper)

### Figures (`results/figures/`)
| File | Paper | Content |
|---|---|---|
| `fig1_sentiment_distribution.png` | Figure 1 | Class distribution |
| `fig2_sentiment_by_airline.png` | Figure 2 | Sentiment mix by airline |
| `fig3_negative_reasons.png` | Figure 3 | Negative reasons by airline (heatmap) |
| `fig6_feature_space.png` | Figure 4 | t-SNE of TF-IDF and GloVe feature spaces |
| `fig7_model_comparison.png` | Figure 5 | Macro-F1 (95 % CI) and accuracy per model |
| `fig8_confusion_matrices.png` | Figure 6 | Confusion matrices, all models |
| `fig9_roc_curves.png` | Figure 7 | One-vs-rest ROC curves |
| `fig11_top_terms.png` | Figure 8 | Most predictive terms (Logistic Regression) |
| `fig13_negative_triage_pr.png` | Figure 9 | Precision-recall for complaint triage |
| `fig12_accuracy_vs_confidence.png` | Figure 10 | Accuracy vs annotator confidence |
| `fig4_tweet_length.png` | Figure A1 | Tweet length by class |
| `fig5_tweets_per_day.png` | Figure A2 | Daily tweet volume |
| `fig10_training_curves.png` | Figure A3 | Neural training curves |

### Tables (`results/tables/`)
| File | Paper | Content |
|---|---|---|
| `summary_stats.json` | Table 1 | Dataset statistics |
| `sentiment_by_airline.csv`, `negative_reasons_*.csv`, `tweets_per_day.csv` | §2.4 | Descriptive breakdowns |
| `preprocessing_ablation.csv`, `selected_preprocessing.json` | Table 2 | Preprocessing ablation + chosen pipeline |
| `feature_space_stats.json` | §4.1 | TF-IDF dimensionality / sparsity |
| `classical_training_summary.json`, `gridsearch_cv_results.csv` | Table 3 | Best hyper-parameters, full CV grid |
| `neural_training_summary.json` | Table 4 | Neural configs, validation search, seed results |
| `test_metrics.csv` | Table 5 | Test metrics + bootstrap CIs |
| `mcnemar_tests.csv` | Table 6 | Significance tests |
| `test_per_class_metrics.csv` | Table 7 | Per-class precision / recall / F1 |
| `airline_sentiment_model_vs_human.csv` | Table 8 | Airline net sentiment: model vs human |
| `negative_triage_operating_points.csv` | §7.2 | Triage thresholds at 90 % / 95 % precision |
| `accuracy_by_annotator_confidence.csv`, `error_pairs_best_model.csv`, `misclassified_examples_best_model.csv` | §6.3, §7.2 | Error analysis |
| `confusion_matrix_best.csv`, `top_terms_per_class.csv`, `evaluation_summary.json` | §6–7 | Supporting tables |

### Models (`results/models/`)
Fitted scikit-learn pipelines (`*.joblib`), PyTorch weights (`bilstm.pt`, `transformer.pt`), the neural
vocabulary, training histories, and the saved test-set predictions used by `src/evaluate.py`.

---

## 6. Expected results

Held-out test set (n = 2,165). Your numbers should match to 3 decimals for the classical models;
neural models may differ slightly on other hardware (see §7).

| Model | Accuracy | Macro-F1 [95 % CI] |
|---|---|---|
| VADER lexicon (no training) | 0.545 | 0.512 [0.488, 0.533] |
| Naive Bayes (TF-IDF) | 0.795 | 0.729 [0.707, 0.751] |
| Logistic Regression (TF-IDF) | 0.808 | 0.759 [0.738, 0.779] |
| **Linear SVM (word + char TF-IDF)** | **0.814** | **0.763 [0.741, 0.783]** |
| Logistic Regression (mean GloVe) | 0.785 | 0.712 [0.689, 0.734] |
| BiLSTM (GloVe) | 0.811 | 0.744 [0.723, 0.767] |
| Transformer (GloVe, from scratch) | 0.799 | 0.740 [0.717, 0.761] |

Other key numbers: the preprocessing ablation selects variant **E** (no stop-word removal + lemmatization,
CV macro-F1 0.742); BiLSTM test macro-F1 over 3 seeds 0.746 ± 0.002; Transformer 0.731 ± 0.009.

**Data-quality fixes applied automatically** (documented in the paper, §2.3):
* 213 duplicate tweets removed before splitting;
* the dataset's "Late Flight" / "Cancelled Flight" text corruption is reversed (`repair_text` in `src/preprocess.py`);
* tweets labelled "Delta" are relabelled "JetBlue" (2,218 of 2,222 are addressed to @JetBlue; airline is
  not a model feature, so only descriptive tables are affected).

---

## 7. Reproducibility notes

* **Fixed randomness.** One seed (`SEED = 42` in `src/config.py`) controls the data split, cross-validation
  folds, model initialisation and bootstrap resampling. The split is saved to `data/splits/` so every model
  sees exactly the same train/validation/test tweets.
* **No test-set leakage.** Duplicates are removed *before* splitting; the preprocessing variant and all
  hyper-parameters are chosen with cross-validation (classical) or the validation split (neural). The test
  set is used once, by `src/evaluate.py`.
* **Determinism.** The classical models are fully deterministic. Neural results are deterministic on the
  same machine and thread count; across different CPUs/BLAS libraries/thread counts expect test macro-F1
  to vary by roughly ±0.01 (the paper reports the spread across three seeds for this reason).
* **Runtime** (2-core CPU, 8 GB RAM): data+EDA < 1 min · classical models ~4 min · feature-space plot ~1 min ·
  neural models ~25-30 min · evaluation ~1 min. Peak memory < 2 GB.
* **Changing the protocol.** Split sizes, CV folds, bootstrap count and CPU workers (`N_JOBS`) are in
  `src/config.py`; neural hyper-parameters are in `HPARAMS` at the top of `src/train_neural.py`.

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `LookupError: Resource stopwords not found` | Run the NLTK download command in §3.2. |
| NLTK `Security Violation ... proxied fetch` | Set `NLTK_ALLOW_PROXIED_URLOPEN=1` before the download command. |
| GloVe download fails / no internet | Download the GloVe URL in §3.4 manually into `data/embeddings/`. |
| `FileNotFoundError: data/Tweets.csv` | Put the Kaggle `Tweets.csv` in `data/`. |
| `--skip-neural` then evaluation fails | Neural predictions must exist in `results/models/`; run `python -m src.train_neural` once. |
| Slow neural training | Expected on CPU; raise `N_JOBS` in `src/config.py` on machines with more cores. |

---

## 9. References (software & data)
* Crowdflower / Figure Eight (2015). *Twitter US Airline Sentiment* [Data set]. Kaggle.
* Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. *EMNLP*.
* Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *ICWSM*.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*, 2825–2830.
* Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*.
* Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly.
