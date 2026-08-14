from __future__ import annotations

import math

import numpy as np
from mindspore import Parameter, Tensor, nn, ops

from ..canonical_spec import ModelSpec
from .common import ExactGELU


class PreNormEncoderLayer(nn.Cell):
    def __init__(self, d_model: int, heads: int, ff_dim: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.LayerNorm((d_model,), epsilon=1e-5)
        self.q = nn.Dense(d_model, d_model)
        self.k = nn.Dense(d_model, d_model)
        self.v = nn.Dense(d_model, d_model)
        self.attention_output = nn.Dense(d_model, d_model)
        self.norm2 = nn.LayerNorm((d_model,), epsilon=1e-5)
        self.linear1 = nn.Dense(d_model, ff_dim)
        self.gelu = ExactGELU()
        self.linear2 = nn.Dense(ff_dim, d_model)

    def _heads(self, value):
        batch, length, _width = value.shape
        return ops.transpose(ops.reshape(value, (batch, length, self.heads, self.head_dim)), (0, 2, 1, 3))

    def construct(self, value):
        normalized = self.norm1(value)
        query = self._heads(self.q(normalized))
        key = self._heads(self.k(normalized))
        item_value = self._heads(self.v(normalized))
        scores = ops.matmul(query, ops.transpose(key, (0, 1, 3, 2))) * self.scale
        attended = ops.matmul(ops.softmax(scores, axis=-1), item_value)
        attended = ops.reshape(ops.transpose(attended, (0, 2, 1, 3)), value.shape)
        value = value + self.attention_output(attended)
        normalized = self.norm2(value)
        return value + self.linear2(self.gelu(self.linear1(normalized)))


class MSTransformerRegressor(nn.Cell):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        cfg = spec.network
        d_model = int(cfg.transformer_d_model or 64)
        self.input_projection = nn.Dense(1, d_model)
        self.position = Parameter(
            Tensor(np.zeros((1, spec.input.feature_count, d_model), dtype=np.float32)),
            name="position",
        )
        self.layers = nn.CellList(
            [
                PreNormEncoderLayer(d_model, int(cfg.transformer_heads or 4), int(cfg.transformer_ff_dim or 256))
                for _ in range(int(cfg.transformer_layers or 2))
            ]
        )
        self.final_norm = nn.LayerNorm((d_model,), epsilon=1e-5)
        self.dense1 = nn.Dense(d_model, 64)
        self.act = nn.SiLU()
        self.output = nn.Dense(64, 1)

    def construct(self, value):
        value = self.input_projection(ops.expand_dims(value, -1)) + self.position
        for layer in self.layers:
            value = layer(value)
        value = self.final_norm(ops.mean(value, axis=1))
        return self.output(self.act(self.dense1(value)))
