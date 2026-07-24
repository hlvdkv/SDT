from __future__ import annotations

import torch
import torch.nn as nn


class SimpleRNAEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int = 5,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 1024,
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=4)
        self.pos_emb = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, length = input_ids.shape
        pos_ids = torch.arange(length, device=input_ids.device).unsqueeze(0).expand(batch_size, length)
        x = self.token_emb(input_ids) + self.pos_emb(pos_ids)
        h = self.encoder(x, src_key_padding_mask=~attention_mask)
        return self.norm(h)


class PairwiseHead(nn.Module):
    def __init__(self, d_model: int, num_classes: int):
        super().__init__()
        pair_dim = d_model * 4 + 1
        self.mlp = nn.Sequential(
            nn.Linear(pair_dim, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        batch_size, length, dim = h.shape
        hi = h.unsqueeze(2).expand(batch_size, length, length, dim)
        hj = h.unsqueeze(1).expand(batch_size, length, length, dim)
        abs_diff = torch.abs(hi - hj)
        prod = hi * hj
        pos = torch.arange(length, device=h.device)
        rel = torch.abs(pos[:, None] - pos[None, :]).float()
        rel = rel.unsqueeze(0).unsqueeze(-1).expand(batch_size, length, length, 1)
        pair_feat = torch.cat([hi, hj, abs_diff, prod, rel], dim=-1)
        return self.mlp(pair_feat)


class RNAPairwiseModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 1024,
    ):
        super().__init__()
        self.encoder = SimpleRNAEncoder(
            vocab_size=5,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )
        self.pairwise_head = PairwiseHead(d_model=d_model, num_classes=num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_ids, attention_mask)
        return self.pairwise_head(h)

