from __future__ import annotations

import torch
from torch import Tensor, nn

from ..canonical_spec import ModelSpec


class RNNRegressor(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        cfg = spec.network
        hidden = int(cfg.rnn_hidden_dim or 128)
        layers = int(cfg.rnn_layers or 1)
        rnn_class = nn.LSTM if cfg.rnn_cell == "lstm" else nn.GRU
        self.input_projection = nn.Linear(1, hidden)
        self.rnn = rnn_class(
            hidden,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=bool(cfg.rnn_bidirectional),
            dropout=cfg.dropout if layers > 1 else 0.0,
        )
        output = hidden * (2 if cfg.rnn_bidirectional else 1)
        self.head = nn.Sequential(nn.Linear(output, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x: Tensor) -> Tensor:
        output, state = self.rnn(self.input_projection(x.unsqueeze(-1)))
        hidden = state[0] if isinstance(state, tuple) else state
        pooled = torch.cat([hidden[-2], hidden[-1]], dim=-1) if self.rnn.bidirectional else hidden[-1]
        if pooled.ndim != 2:
            pooled = output[:, -1, :]
        return self.head(pooled)
