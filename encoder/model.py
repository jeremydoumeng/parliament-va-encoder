"""Regression head on top of OUR pre-trained encoder (step 3) + batched inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from encoder.common import MLM_DIR, OUT

PAD, BOS, EOS = 0, 2, 3


class VARegressor(nn.Module):
    """Mean-pooled encoder -> 2 outputs (valence, arousal)."""

    def __init__(self, encoder_dir: Path | str):
        super().__init__()
        from transformers import RobertaModel
        self.encoder = RobertaModel.from_pretrained(str(encoder_dir), add_pooling_layer=False)
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 2))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        att = (ids != PAD).long()
        h = self.encoder(input_ids=ids, attention_mask=att).last_hidden_state
        m = att.unsqueeze(-1).to(h.dtype)
        return self.head((h * m).sum(1) / m.sum(1).clamp(min=1))


def encoder_max_len() -> int:
    """Longest input the pre-trained encoder accepts (RoBERTa positions start at pad_id + 1)."""
    import json
    cfg = json.loads((MLM_DIR / "model" / "config.json").read_text())
    return int(cfg["max_position_embeddings"]) - 2


def tokenizer():
    import sentencepiece as spm
    return spm.SentencePieceProcessor(model_file=str(OUT / "tokenizer" / "spm.model"))


def encode(sp, texts, max_len: int) -> list[list[int]]:
    max_len = min(max_len, encoder_max_len())
    return [[BOS] + x[: max_len - 2] + [EOS] for x in sp.encode(list(texts))]


def pad(batch: list[list[int]]) -> torch.Tensor:
    L = max(len(x) for x in batch)
    out = torch.full((len(batch), L), PAD, dtype=torch.long)
    for i, x in enumerate(batch):
        out[i, : len(x)] = torch.tensor(x)
    return out


@torch.no_grad()
def predict(model: VARegressor, sp, texts, max_len: int = 128, bs: int = 1024, dev: str = "cuda") -> np.ndarray:
    """(n, 2) predictions; sorts by length for speed, returns in input order."""
    model.eval()
    ids = encode(sp, texts, max_len)
    order = np.argsort([len(x) for x in ids])
    out = np.zeros((len(ids), 2), dtype=np.float32)
    for i in range(0, len(ids), bs):
        idx = order[i:i + bs]
        x = pad([ids[j] for j in idx]).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out[idx] = model(x).float().cpu().numpy()
    return out


def load_finetuned(path: Path | str, dev: str = "cuda") -> VARegressor:
    path = Path(path)
    m = VARegressor(MLM_DIR / "model")
    m.load_state_dict(torch.load(path / "regressor.pt", map_location="cpu"))
    return m.to(dev)
