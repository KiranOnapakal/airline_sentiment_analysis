"""
evaluate.py
-----------
Evaluates every model on the held-out TEST set and produces the tables and
figures for the "Model Evaluation" and "Interpretation" sections.

Metrics
  * Accuracy, macro / weighted Precision, Recall, F1, per-class P/R/F1
  * One-vs-rest ROC-AUC (macro) and average precision
  * 95 % bootstrap confidence intervals (1,000 resamples) for accuracy & macro-F1
  * McNemar's exact test: best model vs every other model (paired errors)

Business-oriented analyses
  * Most predictive terms per class (Logistic Regression coefficients)
  * Accuracy vs. annotator agreement (airline_sentiment_confidence)
  * Negative-tweet triage operating points (precision/recall of the negative class)
  * Model-estimated vs. human-labelled sentiment share per airline (test set)
  * Misclassified examples for qualitative error analysis

Run directly:  python -m src.evaluate      (after train_classical & train_neural)
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

from . import config as C
from .data_loader import load_splits

# Display order: baselines -> classical -> neural (colour = fixed categorical slot)
ORDER = ["VADER lexicon (no training)", "Naive Bayes (TF-IDF)", "Logistic Regression (TF-IDF)",
         "Linear SVM (word+char TF-IDF)", "Logistic Regression (mean GloVe)", "BiLSTM (GloVe)",
         "Transformer (GloVe, from scratch)"]
SHORT = {"VADER lexicon (no training)": "VADER", "Naive Bayes (TF-IDF)": "Naive Bayes",
         "Logistic Regression (TF-IDF)": "LogReg TF-IDF", "Linear SVM (word+char TF-IDF)": "Linear SVM",
         "Logistic Regression (mean GloVe)": "LogReg GloVe", "BiLSTM (GloVe)": "BiLSTM",
         "Transformer (GloVe, from scratch)": "Transformer"}
COLOR = {m: C.CATEGORICAL[i] for i, m in enumerate(ORDER)}


def to_proba(scores):
    """Softmax-normalise SVM decision values so every model yields [0,1] scores."""
    s = np.asarray(scores, dtype=float)
    if s.min() < 0 or not np.allclose(s.sum(1), 1, atol=1e-3):
        e = np.exp(s - s.max(1, keepdims=True)); s = e / e.sum(1, keepdims=True)
    return s


def bootstrap_ci(y, p, fn, n=C.N_BOOTSTRAP, seed=C.SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    vals = np.array([fn(y[i], p[i]) for i in idx])
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(y, a, b):
    """Exact McNemar test on discordant pairs (b01 = A right/B wrong, b10 = reverse)."""
    ra, rb = a == y, b == y
    b01, b10 = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return b01, b10, p


def run():
    C.set_plot_style()
    _, _, test = load_splits()
    y = test["airline_sentiment"].to_numpy(dtype=object)
    preds = {**joblib.load(C.MODEL_DIR / "classical_test_predictions.joblib"),
             **joblib.load(C.MODEL_DIR / "neural_test_predictions.joblib")}
    models = [m for m in ORDER if m in preds]
    Y = label_binarize(y, classes=C.LABELS)

    # ------------------------------------------------------------------ #
    # 1. Metrics table
    # ------------------------------------------------------------------ #
    rows, per_class = [], []
    macro_f1 = lambda a, b: f1_score(a, b, average="macro")
    for m in models:
        yp = np.asarray(preds[m]["y_pred"], dtype=object)
        P = to_proba(preds[m]["scores"])
        pr, rc, f1, _ = precision_recall_fscore_support(y, yp, average="macro", zero_division=0)
        lo, hi = bootstrap_ci(y, yp, macro_f1)
        alo, ahi = bootstrap_ci(y, yp, accuracy_score)
        rows.append({"model": m, "accuracy": accuracy_score(y, yp), "acc_ci_low": alo, "acc_ci_high": ahi,
                     "macro_precision": pr, "macro_recall": rc, "macro_f1": f1,
                     "f1_ci_low": lo, "f1_ci_high": hi,
                     "weighted_f1": f1_score(y, yp, average="weighted"),
                     "roc_auc_macro_ovr": roc_auc_score(Y, P, average="macro"),
                     "avg_precision_macro": average_precision_score(Y, P, average="macro")})
        rep = classification_report(y, yp, labels=C.LABELS, output_dict=True, zero_division=0)
        for lab in C.LABELS:
            per_class.append({"model": m, "class": lab, **{k: rep[lab][k] for k in ("precision", "recall", "f1-score", "support")}})
    met = pd.DataFrame(rows).set_index("model")
    met.to_csv(C.TABLE_DIR / "test_metrics.csv")
    pd.DataFrame(per_class).to_csv(C.TABLE_DIR / "test_per_class_metrics.csv", index=False)
    best = met["macro_f1"].idxmax()
    print(met.round(4).to_string())
    print(f"\n[eval] best model by test macro-F1: {best}")

    # ------------------------------------------------------------------ #
    # 2. McNemar tests vs best model
    # ------------------------------------------------------------------ #
    mc = []
    yb = np.asarray(preds[best]["y_pred"], dtype=object)
    for m in models:
        if m == best:
            continue
        b01, b10, p = mcnemar(y, yb, np.asarray(preds[m]["y_pred"], dtype=object))
        mc.append({"comparison": f"{SHORT[best]} vs {SHORT[m]}", "best_right_other_wrong": b01,
                   "best_wrong_other_right": b10, "p_value": p, "significant_0.05": p < 0.05})
    pd.DataFrame(mc).to_csv(C.TABLE_DIR / "mcnemar_tests.csv", index=False)

    # ------------------------------------------------------------------ #
    # 3. Figure: model comparison (macro-F1 with 95 % CI + accuracy)
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    yy = np.arange(len(models))[::-1]
    for i, m in zip(yy, models):
        r = met.loc[m]
        ax.errorbar(r.macro_f1, i, xerr=[[r.macro_f1 - r.f1_ci_low], [r.f1_ci_high - r.macro_f1]],
                    fmt="o", color=COLOR[m], ms=8, capsize=4, lw=2)
        ax.plot(r.accuracy, i, marker="D", color=COLOR[m], ms=6, mfc="white", mew=2)
        ax.text(0.875, i, f"F1 {r.macro_f1:.3f}   Acc {r.accuracy:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(yy); ax.set_yticklabels([SHORT[m] for m in models])
    ax.set_xlim(met["f1_ci_low"].min() - 0.03, 1.0)
    ax.set_xlabel("Test-set score  (● macro-F1 with 95% bootstrap CI,  ◇ accuracy)")
    ax.set_title("Model comparison on the held-out test set (n = {:,})".format(len(y)))
    ax.grid(axis="y", visible=False)
    fig.savefig(C.FIG_DIR / "fig7_model_comparison.png"); plt.close(fig)

    # ------------------------------------------------------------------ #
    # 4. Confusion matrices (row-normalised) for all trained models
    # ------------------------------------------------------------------ #
    cm_models = [m for m in models if m != "VADER lexicon (no training)"] + ["VADER lexicon (no training)"]
    ncol = 4; nrow = int(np.ceil(len(cm_models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.0 * nrow))
    for ax, m in zip(axes.flat, cm_models):
        cm = confusion_matrix(y, np.asarray(preds[m]["y_pred"], dtype=object), labels=C.LABELS)
        cmn = cm / cm.sum(1, keepdims=True)
        sns.heatmap(cmn, annot=np.array([[f"{cmn[i, j]:.0%}\n({cm[i, j]})" for j in range(3)] for i in range(3)]),
                    fmt="", cmap=C.SEQ_CMAP, vmin=0, vmax=1, cbar=False, ax=ax, linewidths=1, linecolor="white",
                    xticklabels=["neg", "neu", "pos"], yticklabels=["neg", "neu", "pos"], annot_kws={"size": 8})
        ax.set_title(SHORT[m], fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for ax in axes.flat[len(cm_models):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices on the test set (row-normalised: recall per true class)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig8_confusion_matrices.png"); plt.close(fig)
    pd.DataFrame(confusion_matrix(y, yb, labels=C.LABELS), index=C.LABELS, columns=C.LABELS) \
        .to_csv(C.TABLE_DIR / "confusion_matrix_best.csv")

    # ------------------------------------------------------------------ #
    # 5. ROC curves (one-vs-rest) for the best classical & neural models
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    roc_models = [m for m in ["Naive Bayes (TF-IDF)", "Linear SVM (word+char TF-IDF)", "Logistic Regression (TF-IDF)",
                              "BiLSTM (GloVe)", "Transformer (GloVe, from scratch)"] if m in preds]
    for k, (ax, lab) in enumerate(zip(axes, C.LABELS)):
        for m in roc_models:
            P = to_proba(preds[m]["scores"])
            fpr, tpr, _ = roc_curve(Y[:, k], P[:, k])
            ax.plot(fpr, tpr, color=COLOR[m], lw=2, label=f"{SHORT[m]} (AUC {roc_auc_score(Y[:, k], P[:, k]):.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
        ax.set_title(f"{lab.capitalize()} vs rest"); ax.set_xlabel("False positive rate")
        ax.legend(fontsize=7.5, loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.suptitle("One-vs-rest ROC curves (test set)", fontweight="bold"); fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig9_roc_curves.png"); plt.close(fig)

    # ------------------------------------------------------------------ #
    # 6. Training curves of the neural models
    # ------------------------------------------------------------------ #
    hist = joblib.load(C.MODEL_DIR / "nn_histories.joblib")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for m, h in hist.items():
        h = pd.DataFrame(h)
        axes[0].plot(h.epoch, h.train_loss, color=COLOR[m], lw=2, label=f"{SHORT[m]} train")
        axes[0].plot(h.epoch, h.val_loss, color=COLOR[m], lw=2, ls="--", label=f"{SHORT[m]} validation")
        axes[1].plot(h.epoch, h.val_macro_f1, color=COLOR[m], lw=2, marker="o", ms=4, label=SHORT[m])
        b = h.val_macro_f1.idxmax()
        axes[1].annotate(f"best {h.val_macro_f1[b]:.3f}", (h.epoch[b], h.val_macro_f1[b]),
                         xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    axes[0].set_title("Cross-entropy loss (solid = train, dashed = validation)"); axes[0].set_xlabel("Epoch")
    axes[1].set_title("Validation macro-F1 (early-stopping criterion)"); axes[1].set_xlabel("Epoch")
    lo, hi = axes[1].get_ylim(); axes[1].set_ylim(lo, hi + 0.25 * (hi - lo))
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(C.FIG_DIR / "fig10_training_curves.png"); plt.close(fig)

    # ------------------------------------------------------------------ #
    # 7. Interpretability: top LR coefficients per class
    # ------------------------------------------------------------------ #
    lr = joblib.load(C.MODEL_DIR / "logistic_regression.joblib")
    vocab = np.array(lr.named_steps["tfidf"].get_feature_names_out())
    coef = lr.named_steps["clf"].coef_
    top_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    for k, (ax, lab) in enumerate(zip(axes, C.LABELS)):
        idx = np.argsort(coef[k])[::-1][:15]
        for r, i in enumerate(idx):
            top_rows.append({"class": lab, "rank": r + 1, "term": vocab[i], "coefficient": coef[k, i]})
        ax.barh(vocab[idx][::-1], coef[k, idx][::-1], color=C.PALETTE[lab], height=0.7)
        ax.set_title(f"Top terms -> {lab}"); ax.set_xlabel("LR coefficient")
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=8.5)
    fig.suptitle("Most predictive terms (Logistic Regression, TF-IDF)", fontweight="bold")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig11_top_terms.png"); plt.close(fig)
    pd.DataFrame(top_rows).to_csv(C.TABLE_DIR / "top_terms_per_class.csv", index=False)

    # ------------------------------------------------------------------ #
    # 8. Accuracy vs annotator confidence (best model)
    # ------------------------------------------------------------------ #
    conf = test["airline_sentiment_confidence"].values
    # confidence is concentrated at 1.0 and at ~0.65-0.70 (2 of 3 annotators agree)
    bins = pd.cut(conf, [0, 0.5, 0.67, 0.7, 0.999, 1.0],
                  labels=["< 0.50", "0.50-0.67", "0.67-0.70", "0.70-0.99", "1.00\n(unanimous)"])
    ca = (pd.DataFrame({"bin": bins, "correct": yb == y}).groupby("bin", observed=True)["correct"]
          .agg(["mean", "size"]).rename(columns={"mean": "accuracy", "size": "n"}))
    ca.to_csv(C.TABLE_DIR / "accuracy_by_annotator_confidence.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(ca.index.astype(str), ca["accuracy"], color=C.CATEGORICAL[0], width=0.6)
    for i, (a, n) in enumerate(zip(ca["accuracy"], ca["n"])):
        ax.text(i, a + 0.01, f"{a:.0%}\n(n={n})", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 1.12); ax.set_xlabel("Annotator confidence in the gold label")
    ax.set_ylabel("Accuracy"); ax.set_title(f"{SHORT[best]}: accuracy vs. label certainty")
    ax.grid(axis="x", visible=False)
    fig.savefig(C.FIG_DIR / "fig12_accuracy_vs_confidence.png"); plt.close(fig)

    # ------------------------------------------------------------------ #
    # 9. Negative-tweet triage operating points (best probabilistic model)
    # ------------------------------------------------------------------ #
    prob_models = [m for m in models if m not in ("VADER lexicon (no training)",)]
    best_prob = max(prob_models, key=lambda m: met.loc[m, "macro_f1"])
    Pn = to_proba(preds[best_prob]["scores"])[:, 0]
    prec, rec, thr = precision_recall_curve(Y[:, 0], Pn)
    ops = []
    for target in (0.90, 0.95):
        ok = np.where(prec[:-1] >= target)[0]
        i = ok[np.argmax(rec[ok])]
        ops.append({"model": best_prob, "target_precision": target, "threshold": float(thr[i]),
                    "precision": float(prec[i]), "recall": float(rec[i]),
                    "share_of_all_tweets_flagged": float((Pn >= thr[i]).mean())})
    pd.DataFrame(ops).to_csv(C.TABLE_DIR / "negative_triage_operating_points.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(rec, prec, color=COLOR[best_prob], lw=2, label=f"{SHORT[best_prob]} (AP {average_precision_score(Y[:, 0], Pn):.3f})")
    for o in ops:
        ax.plot(o["recall"], o["precision"], "o", color=C.INK, ms=7)
        ax.annotate(f"P={o['precision']:.2f}, R={o['recall']:.2f}", (o["recall"], o["precision"]),
                    xytext=(-10, -16), textcoords="offset points", ha="right", fontsize=8.5)
    ax.axhline(Y[:, 0].mean(), ls="--", color="#bbbbbb", lw=1)
    ax.text(0.02, Y[:, 0].mean() + 0.01, "base rate", fontsize=8, color=C.INK2)
    ax.set_xlabel("Recall (share of negative tweets caught)"); ax.set_ylabel("Precision")
    ax.set_ylim(0.55, 1.01); ax.set_title("Triage of negative tweets: precision-recall"); ax.legend(loc="lower left")
    fig.savefig(C.FIG_DIR / "fig13_negative_triage_pr.png"); plt.close(fig)

    # ------------------------------------------------------------------ #
    # 10. Model-estimated vs human sentiment share per airline (test set)
    # ------------------------------------------------------------------ #
    t = test.assign(pred=yb)
    est = pd.DataFrame({
        "human_negative_pct": t.groupby("airline")["airline_sentiment"].apply(lambda s: (s == "negative").mean() * 100),
        "model_negative_pct": t.groupby("airline")["pred"].apply(lambda s: (s == "negative").mean() * 100),
        "human_net_sentiment": t.groupby("airline")["airline_sentiment"].apply(
            lambda s: ((s == "positive").mean() - (s == "negative").mean()) * 100),
        "model_net_sentiment": t.groupby("airline")["pred"].apply(
            lambda s: ((s == "positive").mean() - (s == "negative").mean()) * 100),
        "n_test": t.groupby("airline").size()}).sort_values("human_net_sentiment")
    est["abs_error_net"] = (est.model_net_sentiment - est.human_net_sentiment).abs()
    est.to_csv(C.TABLE_DIR / "airline_sentiment_model_vs_human.csv")

    # ------------------------------------------------------------------ #
    # 11. Error analysis examples
    # ------------------------------------------------------------------ #
    err = test.loc[yb != y, ["text", "airline", "airline_sentiment", "airline_sentiment_confidence"]].copy()
    err["predicted"] = yb[yb != y]
    err.sort_values("airline_sentiment_confidence", ascending=False).to_csv(
        C.TABLE_DIR / "misclassified_examples_best_model.csv", index=False)
    pair = (err.groupby(["airline_sentiment", "predicted"]).size().sort_values(ascending=False)
            .rename("count").reset_index())
    pair.to_csv(C.TABLE_DIR / "error_pairs_best_model.csv", index=False)

    with open(C.TABLE_DIR / "evaluation_summary.json", "w") as f:
        json.dump({"best_model": best, "best_probabilistic_model": best_prob,
                   "best_metrics": met.loc[best].to_dict(), "triage": ops,
                   "error_pairs": pair.head(6).to_dict("records")}, f, indent=2, default=float)
    return met


if __name__ == "__main__":
    run()
