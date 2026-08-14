from __future__ import annotations

import numpy as np
from mindspore import Parameter, Tensor, nn, ops

from ..canonical_spec import ModelSpec


class MSReferenceGRURegressor(nn.Cell):
    """Single-layer, unidirectional PyTorch-compatible GRU for production v1."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        hidden = int(spec.network.rnn_hidden_dim or 128)
        self.hidden_size = hidden
        self.feature_count = spec.input.feature_count
        self.input_projection = nn.Dense(1, hidden)
        self.w_ih = Parameter(Tensor(np.zeros((3 * hidden, hidden), dtype=np.float32)), name="w_ih")
        self.w_hh = Parameter(Tensor(np.zeros((3 * hidden, hidden), dtype=np.float32)), name="w_hh")
        self.b_ih = Parameter(Tensor(np.zeros((3 * hidden,), dtype=np.float32)), name="b_ih")
        self.b_hh = Parameter(Tensor(np.zeros((3 * hidden,), dtype=np.float32)), name="b_hh")
        self.dense1 = nn.Dense(hidden, 64)
        self.act = nn.SiLU()
        self.output = nn.Dense(64, 1)

    def construct(self, value):
        tokens = self.input_projection(ops.expand_dims(value, -1))
        hidden = ops.zeros((tokens.shape[0], self.hidden_size), tokens.dtype)
        w_ih_t = ops.transpose(self.w_ih, (1, 0))
        w_hh_t = ops.transpose(self.w_hh, (1, 0))
        for step in range(self.feature_count):
            gates_input = ops.matmul(tokens[:, step, :], w_ih_t) + self.b_ih
            gates_hidden = ops.matmul(hidden, w_hh_t) + self.b_hh
            input_r, input_z, input_n = ops.split(gates_input, self.hidden_size, axis=1)
            hidden_r, hidden_z, hidden_n = ops.split(gates_hidden, self.hidden_size, axis=1)
            reset = ops.sigmoid(input_r + hidden_r)
            update = ops.sigmoid(input_z + hidden_z)
            new = ops.tanh(input_n + reset * hidden_n)
            hidden = (1.0 - update) * new + update * hidden
        return self.output(self.act(self.dense1(hidden)))
