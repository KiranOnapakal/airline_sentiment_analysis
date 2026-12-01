"""
feature_space.py
----------------
Visualises the two feature spaces used in the study on the test tweets:

  left : TF-IDF (word 1-2 grams)  -> TruncatedSVD (50-d) -> t-SNE (2-d)
  right: mean GloVe-Twitter vector (100-d)               -> t-SNE (2-d)

Also reports the dimensionality / sparsity of the TF-IDF matrix.
Output: results/figures/fig6_feature_space.png, results/tables/feature_space_stats.json

Run directly:  python -m src.feature_space   (after train_classical)
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

from . import config as C
from .data_loader import load_splits
from .features import MeanEmbeddingVectorizer, load_glove
from .preprocess import clean_classical, clean_neural


def run():
    C.set_plot_style()
    _, _, test = load_splits()
    y = test["airline_sentiment"].values
    sel = json.load(open(C.TABLE_DIR / "selected_preprocessing.json"))["settings"]

    lr = joblib.load(C.MODEL_DIR / "logistic_regression.joblib")       # fitted TF-IDF lives inside
    tfidf = lr.named_steps["tfidf"]
    Xt = tfidf.transform(test["text"].map(lambda t: clean_classical(t, **sel)).to_numpy(dtype=object))
    stats = {"tfidf_features": int(Xt.shape[1]), "test_docs": int(Xt.shape[0]),
             "mean_nonzero_per_doc": float(Xt.getnnz(axis=1).mean()),
             "sparsity_pct": float(100 * (1 - Xt.nnz / (Xt.shape[0] * Xt.shape[1])))}
    Z1 = TSNE(2, random_state=C.SEED, init="pca", perplexity=30).fit_transform(
        TruncatedSVD(50, random_state=C.SEED).fit_transform(Xt))

    toks = test["text"].map(clean_neural).tolist()
    glove = load_glove({t for l in toks for t in l})
    Xe = MeanEmbeddingVectorizer(glove).transform(toks)
    Z2 = TSNE(2, random_state=C.SEED, init="pca", perplexity=30).fit_transform(Xe)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, Z, title in [(axes[0], Z1, f"TF-IDF ({Xt.shape[1]:,}-d sparse) -> SVD-50 -> t-SNE"),
                         (axes[1], Z2, "Mean GloVe-Twitter (100-d dense) -> t-SNE")]:
        for lab in ["neutral", "positive", "negative"]:          # draw majority class last
            m = y == lab
            ax.scatter(Z[m, 0], Z[m, 1], s=7, alpha=0.55, color=C.PALETTE[lab], label=lab.capitalize(),
                       edgecolors="none")
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, markerscale=2.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Feature space of the test tweets (2-D projection)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(C.FIG_DIR / "fig6_feature_space.png"); plt.close(fig)
    json.dump(stats, open(C.TABLE_DIR / "feature_space_stats.json", "w"), indent=2)
    print("[feature-space]", stats)


if __name__ == "__main__":
    run()
