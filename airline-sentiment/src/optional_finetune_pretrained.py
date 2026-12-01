"""
optional_finetune_pretrained.py      (OPTIONAL EXTENSION - not part of run_all.py)
-------------------------------------------------------------------------------
Fine-tunes a *pre-trained* Transformer (default: DistilRoBERTa, Sanh et al., 2019;
Liu et al., 2019) on the same train / validation / test split, so its scores are
directly comparable with the models in the paper.

Why optional?  It needs (a) internet access to huggingface.co to download the
weights and (b) ideally a GPU (~5 min on a GPU, ~1-2 h on a laptop CPU). The
results reported in the paper were produced in an environment without access
to the Hugging Face hub, so this model is discussed as future work there.

Usage
    pip install transformers torch
    python -m src.optional_finetune_pretrained                    # DistilRoBERTa
    python -m src.optional_finetune_pretrained --model cardiffnlp/twitter-roberta-base-sentiment-latest
    python -m src.optional_finetune_pretrained --smoke-test        # offline code check (random weights)

Outputs: results/tables/pretrained_transformer_metrics.json
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

from . import config as C
from .data_loader import load_splits
from .preprocess import repair_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert/distilroberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--smoke-test", action="store_true",
                    help="tiny randomly-initialised RoBERTa + 200 tweets: verifies the code path offline")
    args = ap.parse_args()
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              RobertaConfig, RobertaForSequenceClassification,
                              get_linear_schedule_with_warmup)

    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    train, val, test = load_splits()
    if args.smoke_test:
        train, val, test = train.head(200), val.head(100), test.head(100)

    # Pre-trained models have their own sub-word tokenizer: only light cleaning
    # (dataset repair, @mention / URL placeholders) is appropriate here.
    def prep(s):
        return [repair_text(t).replace("http", " http") for t in s]

    if args.smoke_test:
        from transformers import PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models, pre_tokenizers
        tk = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]")
        cfg = RobertaConfig(vocab_size=8, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=64, num_labels=3, max_position_embeddings=args.max_len + 4,
                            pad_token_id=0)
        model = RobertaForSequenceClassification(cfg)
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=3, id2label=C.ID2LABEL, label2id=C.LABEL2ID, ignore_mismatched_sizes=True)

    def encode(df):
        enc = tok(prep(df["text"]), truncation=True, max_length=args.max_len, padding="max_length",
                  return_tensors="pt")
        y = torch.tensor(df["airline_sentiment"].map(C.LABEL2ID).values)
        return enc["input_ids"], enc["attention_mask"], y

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    Xtr, Mtr, ytr = encode(train); Xva, Mva, yva = encode(val); Xte, Mte, yte = encode(test)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = int(np.ceil(len(Xtr) / args.batch)) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    @torch.no_grad()
    def predict(X, M):
        model.eval(); out = []
        for i in range(0, len(X), 128):
            out.append(model(input_ids=X[i:i + 128].to(dev), attention_mask=M[i:i + 128].to(dev)).logits.cpu())
        return torch.cat(out).softmax(-1).numpy()

    best, best_state = -1, None
    for ep in range(args.epochs):
        model.train(); t0 = time.time()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            loss = model(input_ids=Xtr[idx].to(dev), attention_mask=Mtr[idx].to(dev), labels=ytr[idx].to(dev)).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        f1 = f1_score(yva, predict(Xva, Mva).argmax(1), average="macro")
        print(f"epoch {ep + 1}: val macro-F1 = {f1:.4f} ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    P = predict(Xte, Mte); yp = P.argmax(1)
    res = {"model": args.model if not args.smoke_test else "SMOKE TEST (random weights)",
           "test_accuracy": accuracy_score(yte, yp), "test_macro_f1": f1_score(yte, yp, average="macro"),
           "report": classification_report(yte, yp, target_names=C.LABELS, output_dict=True, zero_division=0)}
    print(json.dumps({k: v for k, v in res.items() if k != "report"}, indent=2))
    if not args.smoke_test:
        with open(C.TABLE_DIR / "pretrained_transformer_metrics.json", "w") as f:
            json.dump(res, f, indent=2, default=float)


if __name__ == "__main__":
    main()
