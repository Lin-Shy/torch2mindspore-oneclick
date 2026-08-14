from __future__ import annotations

import torch
from torch import Tensor, nn

from ..canonical_spec import ModelSpec


class TransformerRegressor(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        cfg = spec.network
        d_model = int(cfg.transformer_d_model or 64)
        self.input_projection = nn.Linear(1, d_model)
        self.position = nn.Parameter(torch.zeros(1, spec.input.feature_count, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=int(cfg.transformer_heads or 4),
            dim_feedforward=int(cfg.transformer_ff_dim or 256),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(cfg.transformer_layers or 2))
        if spec.layout_variant == "standard":
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 1))
        else:
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.input_projection(x.unsqueeze(-1)) + self.position[:, : x.shape[1], :]
        encoded = self.encoder(tokens).mean(dim=1)
        if hasattr(self, "norm"):
            encoded = self.norm(encoded)
        return self.head(encoded)
