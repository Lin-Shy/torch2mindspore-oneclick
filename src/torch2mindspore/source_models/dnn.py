from __future__ import annotations

from torch import Tensor, nn

from ..canonical_spec import ModelSpec
from .common import activation


class DNNRegressor(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        cfg = spec.network
        dims = [spec.input.feature_count, *cfg.hidden_dims]
        layers: list[nn.Module] = []
        for source, destination in zip(dims[:-1], dims[1:], strict=True):
            layers.append(nn.Linear(source, destination))
            if cfg.batch_norm and cfg.norm != "layer_norm":
                layers.append(nn.BatchNorm1d(destination))
            elif cfg.norm == "layer_norm":
                layers.append(nn.LayerNorm(destination))
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            layers.append(activation(cfg.activation))
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
