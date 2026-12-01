"""
models_nn.py
------------
PyTorch neural architectures.

* BiLSTMClassifier      - Recurrent Neural Network (Hochreiter & Schmidhuber, 1997)
    GloVe embedding -> SpatialDropout -> 1-layer bidirectional LSTM
    -> [masked max-pool ; masked mean-pool] -> dropout -> linear(3)

* TransformerClassifier - Transformer encoder (Vaswani et al., 2017) trained
    from scratch on top of GloVe embeddings:
    GloVe embedding -> linear projection to d_model -> + learned positions
    -> N x (multi-head self-attention + feed-forward, pre-LayerNorm)
    -> masked mean-pool -> dropout -> linear(3)
"""
import torch
import torch.nn as nn


def _masked_mean(h, mask):
    """Mean over real (non-pad) tokens. h: [B,T,D], mask: [B,T] (True = token)."""
    m = mask.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


def _masked_max(h, mask):
    return h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values


class BiLSTMClassifier(nn.Module):
    def __init__(self, emb_matrix, hidden=128, n_classes=3, dropout=0.5,
                 emb_dropout=0.25, freeze_emb=False):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.as_tensor(emb_matrix), freeze=freeze_emb, padding_idx=0)
        self.emb_drop = nn.Dropout1d(emb_dropout)           # drops whole embedding channels
        self.lstm = nn.LSTM(emb_matrix.shape[1], hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, n_classes)          # 2 directions x (max + mean)

    def forward(self, ids):
        mask = ids != 0
        x = self.emb(ids)                                    # [B,T,E]
        x = self.emb_drop(x.transpose(1, 2)).transpose(1, 2)
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=ids.size(1))
        feats = torch.cat([_masked_max(h, mask), _masked_mean(h, mask)], dim=1)
        return self.out(self.drop(feats))


class TransformerClassifier(nn.Module):
    def __init__(self, emb_matrix, d_model=128, n_heads=4, n_layers=2, ff=256,
                 max_len=64, n_classes=3, dropout=0.2, freeze_emb=False):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.as_tensor(emb_matrix), freeze=freeze_emb, padding_idx=0)
        self.proj = nn.Linear(emb_matrix.shape[1], d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, ids):
        mask = ids != 0
        pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        x = self.proj(self.emb(ids)) + self.pos(pos)
        h = self.encoder(x, src_key_padding_mask=~mask)
        h = self.norm(h)
        return self.out(self.drop(_masked_mean(h, mask)))
