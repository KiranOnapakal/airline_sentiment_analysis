"""
train_classical.py
------------------
Classical machine-learning models on TF-IDF / averaged-embedding features.

Steps
 1. Preprocessing ablation  - 5-fold CV on the TRAINING set only, to justify each
                               cleaning step (stop words, negations, lemmatisation).
                               The best-scoring variant is then used for all models.
 2. Hyper-parameter search  - GridSearchCV (5-fold, stratified, macro-F1) for
      * Multinomial Naive Bayes      (word TF-IDF)
      * Logistic Regression          (word TF-IDF)
      * Linear SVM                   (word + char TF-IDF)
      * Logistic Regression          (mean GloVe embedding)  -> embedding baseline
      * VADER lexicon (no training)                          -> rule-based baseline
    Models are fitted on train+validation (the neural nets need the validation
    set for early stopping; the classical models use CV instead) and scored once
    on the untouched test set.
 3. Saves fitted models, test-set predictions/scores and CV results.

Run directly:  python -m src.train_classical
"""
import json
import time
from functools import partial

import joblib
import numpy as np
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import config as C
from .data_loader import load_splits
from .features import MeanEmbeddingVectorizer, load_glove, word_char_tfidf, word_tfidf
from .preprocess import clean_classical, clean_neural

CV = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)


ABLATION_VARIANTS = {
    "A. Minimal: lowercase, tokenize, strip URLs/@mentions/punctuation":
        dict(remove_stopwords="none", lemmatize=False),
    "B. A + remove full NLTK stop-word list": dict(remove_stopwords="all", lemmatize=False),
    "C. A + remove NLTK stop words, keep negations": dict(remove_stopwords="keep_negations", lemmatize=False),
    "D. A + remove light stop-word list": dict(remove_stopwords="light", lemmatize=False),
    "E. A + POS-aware lemmatization": dict(remove_stopwords="none", lemmatize=True),
    "F. C + lemmatization (textbook pipeline)": dict(remove_stopwords="keep_negations", lemmatize=True),
    "G. D + lemmatization": dict(remove_stopwords="light", lemmatize=True),
}


def preprocessing_ablation(train: pd.DataFrame):
    """
    Macro-F1 (5-fold CV on the TRAINING split only) of one fixed
    LR + TF-IDF(1-2 gram) model under each cleaning variant.
    The best variant becomes the preprocessing used by every classical model,
    so the choice is made on evidence without ever looking at the test set.
    A final check measures the effect of keeping the airline @mentions.
    """
    y = train["airline_sentiment"].to_numpy(dtype=object)
    model = Pipeline([("tfidf", word_tfidf((1, 2))),
                      ("clf", LogisticRegression(C=5, max_iter=2000, class_weight="balanced"))])

    def score(kw):
        X = train["text"].map(lambda t: clean_classical(t, **kw)).to_numpy(dtype=object)
        s = cross_val_score(model, X, y, cv=CV, scoring="f1_macro", n_jobs=C.N_JOBS)
        return s, len(set(" ".join(X).split())), float(np.mean([len(x.split()) for x in X]))

    rows = []
    for name, kw in ABLATION_VARIANTS.items():
        s, vocab, ntok = score(kw)
        rows.append({"variant": name, "settings": json.dumps(kw), "cv_macro_f1_mean": s.mean(),
                     "cv_macro_f1_std": s.std(), "vocabulary_size": vocab, "mean_tokens": ntok})
        print(f"[ablation] {name:<68s} F1={s.mean():.4f} ± {s.std():.4f}  vocab={vocab}")
    df = pd.DataFrame(rows)
    best = df.loc[df["cv_macro_f1_mean"].idxmax()]
    best_kw = json.loads(best["settings"])

    # Does keeping the airline handle help? (identity leakage check)
    s, vocab, ntok = score({**best_kw, "remove_mentions": False})
    df.loc[len(df)] = {"variant": "H. Best variant but airline @mentions kept as tokens",
                       "settings": json.dumps({**best_kw, "remove_mentions": False}),
                       "cv_macro_f1_mean": s.mean(), "cv_macro_f1_std": s.std(),
                       "vocabulary_size": vocab, "mean_tokens": ntok}
    print(f"[ablation] {'H. best + @mentions kept':<68s} F1={s.mean():.4f} ± {s.std():.4f}")
    df["selected"] = df["variant"] == best["variant"]
    df.to_csv(C.TABLE_DIR / "preprocessing_ablation.csv", index=False)
    with open(C.TABLE_DIR / "selected_preprocessing.json", "w") as f:
        json.dump({"variant": best["variant"], "settings": best_kw}, f, indent=2)
    print(f"[ablation] SELECTED -> {best['variant']}")
    return df, best_kw


def model_specs(glove_vectors):
    """(name, pipeline, param_grid, input_kind) for every classical model."""
    return [
        ("Naive Bayes (TF-IDF)",
         Pipeline([("tfidf", word_tfidf()), ("clf", MultinomialNB())]),
         {"tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__min_df": [1, 2],
          "clf__alpha": [0.05, 0.1, 0.3, 0.5, 1.0], "clf__fit_prior": [True, False]},
         "classical"),
        ("Logistic Regression (TF-IDF)",
         Pipeline([("tfidf", word_tfidf()),
                   ("clf", LogisticRegression(max_iter=3000))]),
         {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__C": [1, 3, 5, 10, 20],
          "clf__class_weight": [None, "balanced"]},
         "classical"),
        ("Linear SVM (word+char TF-IDF)",
         Pipeline([("tfidf", word_char_tfidf()), ("clf", LinearSVC(max_iter=10000))]),
         {"tfidf__word__ngram_range": [(1, 1), (1, 2)], "clf__C": [0.05, 0.1, 0.2, 0.5, 1.0],
          "clf__class_weight": [None, "balanced"]},
         "classical"),
        ("Logistic Regression (mean GloVe)",
         Pipeline([("emb", MeanEmbeddingVectorizer(glove_vectors)), ("sc", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=3000))]),
         {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]},
         "neural_tokens"),
    ]


def vader_predict(texts):
    """Rule-based lexicon baseline (Hutto & Gilbert, 2014): compound >= .05 pos, <= -.05 neg."""
    sia = SentimentIntensityAnalyzer()
    comp = np.array([sia.polarity_scores(t)["compound"] for t in texts])
    pred = np.where(comp >= 0.05, "positive", np.where(comp <= -0.05, "negative", "neutral"))
    # pseudo-probabilities for ROC: map compound to [neg, neu, pos] scores
    scores = np.stack([np.clip(-comp, 0, 1), 1 - np.abs(comp), np.clip(comp, 0, 1)], axis=1)
    return pred, scores


def run():
    train, val, test = load_splits()
    trval = pd.concat([train, val], ignore_index=True)

    _, best_kw = preprocessing_ablation(train)
    cleaner = partial(clean_classical, **best_kw)    # evidence-selected pipeline

    # Cleaned text for each input kind
    clean = {
        "classical": {d: df["text"].map(cleaner).to_numpy(dtype=object) for d, df in (("trval", trval), ("test", test))},
        "neural_tokens": {d: df["text"].map(clean_neural).tolist() for d, df in (("trval", trval), ("test", test))},
    }
    vocab = {t for toks in clean["neural_tokens"]["trval"] + clean["neural_tokens"]["test"] for t in toks}
    glove = load_glove(vocab)

    y_trval = trval["airline_sentiment"].to_numpy(dtype=object)
    results, preds, cv_rows = {}, {}, []
    for name, pipe, grid, kind in model_specs(glove):
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=CV, n_jobs=C.N_JOBS, refit=True)
        gs.fit(clean[kind]["trval"], y_trval)
        X_test = clean[kind]["test"]
        clf = gs.best_estimator_
        y_pred = clf.predict(X_test)
        scores = clf.predict_proba(X_test) if hasattr(clf, "predict_proba") else clf.decision_function(X_test)
        # all sklearn classifiers order classes alphabetically = C.LABELS
        assert list(clf.classes_) == C.LABELS
        preds[name] = {"y_pred": y_pred, "scores": scores}
        results[name] = {"best_params": {k: str(v) for k, v in gs.best_params_.items()},
                         "cv_macro_f1": gs.best_score_,
                         "cv_macro_f1_std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
                         "n_grid_candidates": len(gs.cv_results_["params"]),
                         "fit_seconds": round(time.time() - t0, 1)}
        joblib.dump(clf, C.MODEL_DIR / (name.split(" (")[0].replace(" ", "_").lower()
                                        + ("_glove" if "GloVe" in name else "") + ".joblib"))
        cvr = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        cvr.insert(0, "model", name); cv_rows.append(cvr)
        print(f"[classical] {name:<35s} CV-F1={gs.best_score_:.4f}  best={gs.best_params_}  "
              f"({results[name]['fit_seconds']}s)")

    # Lexicon baseline
    y_pred, scores = vader_predict(test["text"].to_numpy(dtype=object))
    preds["VADER lexicon (no training)"] = {"y_pred": y_pred, "scores": scores}
    results["VADER lexicon (no training)"] = {"best_params": {}, "cv_macro_f1": None}

    pd.concat(cv_rows).to_csv(C.TABLE_DIR / "gridsearch_cv_results.csv", index=False)
    with open(C.TABLE_DIR / "classical_training_summary.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    joblib.dump(preds, C.MODEL_DIR / "classical_test_predictions.joblib")
    return results, preds


if __name__ == "__main__":
    run()
