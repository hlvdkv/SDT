from __future__ import annotations

import torch
import torch.nn as nn
from multimolecule import RiNALMoModel


class PairwiseHead(nn.Module):
    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        pair_dim = d_model * 4 + 1
        self.mlp = nn.Sequential(
            nn.Linear(pair_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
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


class RNAPairwiseRiNALMo(nn.Module):
    def __init__(
        self,
        model_name: str = "multimolecule/rinalmo-mega",
        num_classes: int = 14,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.backbone = RiNALMoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.pairwise_head = PairwiseHead(
            d_model=hidden_size,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.pairwise_head(out.last_hidden_state)

