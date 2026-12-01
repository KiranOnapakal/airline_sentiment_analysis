"""
features.py
-----------
Feature-extraction modules.

* TF-IDF (word n-grams, optionally + character n-grams) for the classical models.
    w(t, d) = (1 + log tf(t, d)) * (log((1 + N) / (1 + df(t))) + 1), then L2-normalised
  `sublinear_tf=True` dampens repeated words ("delay delay delay").

* GloVe-Twitter word embeddings (100-d, Pennington et al., 2014):
    - `load_glove`            : read the pre-trained vectors for our vocabulary
    - `MeanEmbeddingVectorizer`: average word vectors -> one 100-d document vector
    - `build_embedding_matrix`: initial weights for the neural networks' embedding layer
"""
import gzip
import urllib.request

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from . import config as C


# --------------------------------------------------------------------------- #
# TF-IDF
# --------------------------------------------------------------------------- #
def word_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.95):
    """Word-level TF-IDF on the already-cleaned (space-joined) text."""
    return TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df,
                           sublinear_tf=True, token_pattern=r"\S+")


def word_char_tfidf(word_ngrams=(1, 2), char_ngrams=(2, 5)):
    """
    Word n-grams + character n-grams (within word boundaries).
    Character n-grams are robust to misspellings and creative spelling that
    are common on Twitter ("thnx", "luv", "worstairlineever").
    """
    return FeatureUnion([
        ("word", word_tfidf(word_ngrams)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=char_ngrams,
                                 min_df=3, sublinear_tf=True, max_features=60_000)),
    ])


# --------------------------------------------------------------------------- #
# GloVe word embeddings
# --------------------------------------------------------------------------- #
def download_glove():
    """Download GloVe-Twitter-100 (~390 MB, once) into data/embeddings/."""
    if C.GLOVE_PATH.exists():
        return C.GLOVE_PATH
    print(f"[glove] downloading {C.GLOVE_URL}\n        -> {C.GLOVE_PATH} (~390 MB, one-off)")
    urllib.request.urlretrieve(C.GLOVE_URL, C.GLOVE_PATH)
    return C.GLOVE_PATH


def load_glove(vocab: set) -> dict:
    """
    Return {word: vector} for words in `vocab` only (keeps memory small).
    A filtered cache (data/embeddings/glove_subset.npz) makes reruns fast.
    """
    cache = C.EMB_DIR / "glove_subset.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        vecs = dict(zip(z["words"].tolist(), z["vectors"]))
        if vocab <= set(z["vocab"].tolist()):
            return {w: v for w, v in vecs.items() if w in vocab}
    path = download_glove()
    print("[glove] reading vectors (1.2M words, ~1-2 min) ...")
    vecs = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        next(f)  # header line: "<n_words> <dim>"
        for line in f:
            w, rest = line.split(" ", 1)
            if w in vocab:
                vecs[w] = np.asarray(rest.split(), dtype=np.float32)
    np.savez(cache, words=np.array(list(vecs.keys()), dtype=object),
             vectors=np.stack(list(vecs.values())), vocab=np.array(sorted(vocab), dtype=object))
    print(f"[glove] {len(vecs):,}/{len(vocab):,} vocabulary words found in GloVe")
    return vecs


class MeanEmbeddingVectorizer(BaseEstimator, TransformerMixin):
    """Represent a tweet as the average of its words' GloVe vectors."""

    def __init__(self, vectors: dict, dim: int = C.EMB_DIM):
        self.vectors = vectors
        self.dim = dim

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = np.zeros((len(X), self.dim), dtype=np.float32)
        for i, toks in enumerate(X):
            v = [self.vectors[t] for t in toks if t in self.vectors]
            if v:
                out[i] = np.mean(v, axis=0)
        return out


def build_embedding_matrix(itos: list, vectors: dict, dim: int = C.EMB_DIM, seed: int = C.SEED):
    """
    Rows follow the vocabulary order `itos`. Words missing from GloVe get small
    random vectors; index 0 (<pad>) is all zeros. Returns (matrix, coverage).
    """
    rng = np.random.default_rng(seed)
    M = rng.normal(0, 0.3, size=(len(itos), dim)).astype(np.float32)
    M[0] = 0.0
    hits = 0
    for i, w in enumerate(itos):
        if w in vectors:
            M[i] = vectors[w]; hits += 1
    return M, hits / len(itos)
