from __future__ import annotations

from mindspore import nn, ops

from ..canonical_spec import ModelSpec
from .common import activation


class CNNBlock(nn.Cell):
    def __init__(self, source: int, destination: int, spec: ModelSpec) -> None:
        super().__init__()
        kernel = int(spec.network.cnn_kernel_size or 3)
        self.conv = nn.Conv1d(source, destination, kernel, pad_mode="pad", padding=kernel // 2, has_bias=True)
        self.norm = nn.BatchNorm1d(destination, eps=1e-5)
        self.act = activation(spec.network.activation)

    def construct(self, value):
        return self.act(self.norm(self.conv(value)))


class MSCNNRegressor(nn.Cell):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        source = 1
        blocks: list[CNNBlock] = []
        for destination in spec.network.cnn_channels:
            blocks.append(CNNBlock(source, destination, spec))
            source = destination
        self.blocks = nn.CellList(blocks)
        flattened = source * spec.input.feature_count
        self.norm = nn.LayerNorm((flattened,), epsilon=1e-5)
        self.dense1 = nn.Dense(flattened, 128)
        self.act1 = activation(spec.network.activation)
        self.dense2 = nn.Dense(128, 64)
        self.act2 = activation(spec.network.activation)
        self.output = nn.Dense(64, 1)

    def construct(self, value):
        value = ops.expand_dims(value, 1)
        for block in self.blocks:
            value = block(value)
        value = ops.reshape(value, (value.shape[0], -1))
        value = self.act1(self.dense1(self.norm(value)))
        value = self.act2(self.dense2(value))
        return self.output(value)
