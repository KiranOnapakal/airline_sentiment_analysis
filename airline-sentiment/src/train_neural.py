"""
train_neural.py
---------------
Trains the deep-learning models (BiLSTM RNN and Transformer encoder).

Training strategy
 * Input: GloVe-style tokens from `clean_neural` (stop words kept - order matters).
 * Vocabulary built from the TRAINING split only (tokens seen >= 2 times, or
   present in GloVe); unseen words map to <unk>.
 * Embedding layer initialised with GloVe-Twitter-100 and fine-tuned.
 * Optimiser: AdamW; Transformer uses linear warm-up + linear decay.
 * Loss: cross-entropy, optionally class-weighted (inverse frequency).
 * Validation search (2 x 2 grid, seed 42): class weighting {none, balanced}
   x embedding layer {fine-tuned, frozen}. Freezing GloVe is a regulariser
   that matters for the data-hungry Transformer.
 * Early stopping on validation macro-F1 (patience epochs); best weights kept.
 * Robustness: the selected configuration is re-trained with 3 random seeds;
   we report mean ± SD and keep the seed-42 model for test-set comparisons.

Run directly:  python -m src.train_neural
"""
import json
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from . import config as C
from .data_loader import load_splits
from .features import build_embedding_matrix, load_glove
from .models_nn import BiLSTMClassifier, TransformerClassifier
from .preprocess import clean_neural

torch.set_num_threads(max(1, C.N_JOBS))
MAX_LEN = 64
SEEDS = [42, 7, 2024]

# Hyper-parameters (architecture sizes chosen a priori from common practice
# for short texts; class weighting and embedding freezing searched on validation).
HPARAMS = {
    "BiLSTM (GloVe)": dict(arch="bilstm", hidden=128, dropout=0.5, emb_dropout=0.25,
                           lr=1e-3, weight_decay=1e-4, batch=64, epochs=20, patience=4, warmup=0.0),
    "Transformer (GloVe, from scratch)": dict(arch="transformer", d_model=128, n_heads=4, n_layers=2, ff=256,
                                              dropout=0.2, lr=5e-4, weight_decay=1e-2, batch=64,
                                              epochs=25, patience=5, warmup=0.1),
}


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)


class Vocab:
    def __init__(self, token_lists, glove_words, min_freq=2):
        cnt = Counter(t for toks in token_lists for t in toks)
        words = sorted(w for w, c in cnt.items() if c >= min_freq or w in glove_words)
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, token_lists, max_len=MAX_LEN):
        X = np.zeros((len(token_lists), max_len), dtype=np.int64)
        for i, toks in enumerate(token_lists):
            ids = [self.stoi.get(t, 1) for t in toks][:max_len]
            X[i, :len(ids)] = ids
        return torch.as_tensor(X)


def build_model(hp, emb, freeze_emb=False):
    if hp["arch"] == "bilstm":
        return BiLSTMClassifier(emb, hidden=hp["hidden"], dropout=hp["dropout"], emb_dropout=hp["emb_dropout"],
                                freeze_emb=freeze_emb)
    return TransformerClassifier(emb, d_model=hp["d_model"], n_heads=hp["n_heads"], n_layers=hp["n_layers"],
                                 ff=hp["ff"], max_len=MAX_LEN, dropout=hp["dropout"], freeze_emb=freeze_emb)


@torch.no_grad()
def predict_proba(model, X, batch=256):
    model.eval()
    out = [torch.softmax(model(X[i:i + batch]), -1) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def train_one(hp, emb, Xtr, ytr, Xva, yva, class_weight, freeze_emb, seed, verbose=True):
    """Train with early stopping on validation macro-F1; return model + history."""
    set_seed(seed)
    model = build_model(hp, emb, freeze_emb)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=hp["lr"], weight_decay=hp["weight_decay"])
    steps_per_epoch = int(np.ceil(len(Xtr) / hp["batch"]))
    total = steps_per_epoch * hp["epochs"]
    warm = int(hp["warmup"] * total)

    def lr_lambda(step):
        """Linear warm-up then linear decay (Transformer); constant LR when warmup = 0 (BiLSTM)."""
        if hp["warmup"] == 0:
            return 1.0
        if step < warm:
            return (step + 1) / max(1, warm)
        return max(0.0, (total - step) / max(1, total - warm))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    w = None
    if class_weight == "balanced":
        freq = np.bincount(ytr.numpy(), minlength=3)
        w = torch.tensor(len(ytr) / (3 * freq), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)

    best, best_state, bad, hist = -1, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(1, hp["epochs"] + 1):
        model.train(); t0 = time.time(); run_loss = 0.0
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), hp["batch"]):
            idx = perm[i:i + hp["batch"]]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run_loss += loss.item() * len(idx)
        p = predict_proba(model, Xva)
        f1 = f1_score(yva.numpy(), p.argmax(1), average="macro")
        val_loss = float(-np.log(p[np.arange(len(p)), yva.numpy()] + 1e-9).mean())  # unweighted NLL
        hist.append({"epoch": ep, "train_loss": run_loss / len(Xtr), "val_loss": val_loss, "val_macro_f1": f1})
        if verbose:
            print(f"   ep{ep:02d} train_loss={run_loss / len(Xtr):.4f} val_loss={val_loss:.4f} "
                  f"val_F1={f1:.4f} ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best, hist


def run():
    train, val, test = load_splits()
    toks = {n: df["text"].map(clean_neural).tolist() for n, df in (("train", train), ("val", val), ("test", test))}
    y = {n: torch.as_tensor(df["airline_sentiment"].map(C.LABEL2ID).values) for n, df in
         (("train", train), ("val", val), ("test", test))}

    all_vocab = {t for v in toks.values() for l in v for t in l}
    glove = load_glove(all_vocab)
    vocab = Vocab(toks["train"], set(glove))
    emb, coverage = build_embedding_matrix(vocab.itos, glove)
    X = {n: vocab.encode(t) for n, t in toks.items()}
    oov_test = np.mean([t not in vocab.stoi for l in toks["test"] for t in l])
    print(f"[neural] vocab={len(vocab.itos):,}  GloVe coverage={coverage:.1%}  test OOV rate={oov_test:.1%}")
    joblib.dump(vocab, C.MODEL_DIR / "nn_vocab.joblib")

    summary, preds, histories = {}, {}, {}
    for name, hp in HPARAMS.items():
        print(f"\n[neural] === {name} ===")
        # 1) select class weighting x embedding freezing on validation (seed 42)
        sel = {}
        for cw in (None, "balanced"):
            for fr in (False, True):
                print(f" class_weight={cw}  freeze_emb={fr}")
                m, f1, h = train_one(hp, emb, X["train"], y["train"], X["val"], y["val"], cw, fr, seed=42)
                sel[(cw, fr)] = (f1, m, h)
        cw_best, fr_best = max(sel, key=lambda k: sel[k][0])
        print(f" -> selected class_weight={cw_best}, freeze_emb={fr_best} (val F1 {sel[(cw_best, fr_best)][0]:.4f})")
        _, model, hist = sel[(cw_best, fr_best)]
        histories[name] = hist

        # 2) seed robustness (other seeds) on the test set
        seed_scores = []
        p42 = predict_proba(model, X["test"])
        seed_scores.append(f1_score(y["test"].numpy(), p42.argmax(1), average="macro"))
        for s in SEEDS[1:]:
            print(f" seed {s}")
            m_s, _, _ = train_one(hp, emb, X["train"], y["train"], X["val"], y["val"], cw_best, fr_best, seed=s,
                                  verbose=False)
            seed_scores.append(f1_score(y["test"].numpy(), predict_proba(m_s, X["test"]).argmax(1), average="macro"))
        print(f" test macro-F1 over seeds {SEEDS}: {np.round(seed_scores, 4)}")

        preds[name] = {"y_pred": np.array([C.ID2LABEL[i] for i in p42.argmax(1)]), "scores": p42}
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        summary[name] = {"hyperparameters": {**hp, "max_len": MAX_LEN, "class_weight": str(cw_best),
                                             "freeze_embeddings": fr_best},
                         "val_macro_f1": {f"class_weight={k[0]}, freeze_emb={k[1]}": v[0] for k, v in sel.items()},
                         "epochs_trained": len(hist), "best_epoch": int(np.argmax([r["val_macro_f1"] for r in hist]) + 1),
                         "trainable_params": int(n_params),
                         "test_macro_f1_seeds": dict(zip(map(str, SEEDS), map(float, seed_scores))),
                         "test_macro_f1_seed_mean": float(np.mean(seed_scores)),
                         "test_macro_f1_seed_sd": float(np.std(seed_scores, ddof=1))}
        torch.save(model.state_dict(), C.MODEL_DIR / f"{hp['arch']}.pt")

    with open(C.TABLE_DIR / "neural_training_summary.json", "w") as f:
        json.dump({"vocab_size": len(vocab.itos), "glove_coverage": coverage, "test_oov_rate": oov_test,
                   "models": summary}, f, indent=2, default=float)
    joblib.dump(histories, C.MODEL_DIR / "nn_histories.joblib")
    joblib.dump(preds, C.MODEL_DIR / "neural_test_predictions.joblib")
    return summary, preds


if __name__ == "__main__":
    run()
