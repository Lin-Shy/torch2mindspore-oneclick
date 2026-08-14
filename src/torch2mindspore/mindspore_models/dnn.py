from __future__ import annotations

from mindspore import nn

from ..canonical_spec import ModelSpec
from .common import activation


class DNNBlock(nn.Cell):
    def __init__(self, source: int, destination: int, spec: ModelSpec) -> None:
        super().__init__()
        cfg = spec.network
        self.dense = nn.Dense(source, destination)
        if cfg.batch_norm and cfg.norm != "layer_norm":
            self.norm = nn.BatchNorm1d(destination, eps=1e-5)
        elif cfg.norm == "layer_norm":
            self.norm = nn.LayerNorm((destination,), epsilon=1e-5)
        else:
            self.norm = None
        self.act = activation(cfg.activation)

    def construct(self, value):
        value = self.dense(value)
        if self.norm is not None:
            value = self.norm(value)
        return self.act(value)


class MSDNNRegressor(nn.Cell):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        dims = [spec.input.feature_count, *spec.network.hidden_dims]
        self.blocks = nn.CellList(
            [DNNBlock(source, destination, spec) for source, destination in zip(dims[:-1], dims[1:], strict=True)]
        )
        self.output = nn.Dense(dims[-1], 1)

    def construct(self, value):
        for block in self.blocks:
            value = block(value)
        return self.output(value)
