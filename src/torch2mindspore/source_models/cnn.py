from __future__ import annotations

from torch import Tensor, nn

from ..canonical_spec import ModelSpec
from .common import activation


class CNNRegressor(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        cfg = spec.network
        kernel_size = max(1, int(cfg.cnn_kernel_size or 3))
        layers: list[nn.Module] = []
        source_channels = 1
        for output_channels in cfg.cnn_channels:
            layers.extend(
                [
                    nn.Conv1d(source_channels, output_channels, kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(output_channels),
                    activation(cfg.activation),
                ]
            )
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            source_channels = output_channels
        self.encoder = nn.Sequential(*layers)
        flattened = source_channels * spec.input.feature_count
        head: list[nn.Module] = [
            nn.Flatten(start_dim=1),
            nn.LayerNorm(flattened),
            nn.Linear(flattened, 128),
            activation(cfg.activation),
        ]
        if spec.layout_variant == "standard" and cfg.dropout > 0:
            head.append(nn.Dropout(cfg.dropout))
        head.extend([nn.Linear(128, 64), activation(cfg.activation), nn.Linear(64, 1)])
        self.head = nn.Sequential(*head)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.encoder(x.unsqueeze(1)))
