from __future__ import annotations

import math

from mindspore import nn, ops


class ExactGELU(nn.Cell):
    def construct(self, value):
        return 0.5 * value * (1.0 + ops.erf(value / math.sqrt(2.0)))


def activation(name: str) -> nn.Cell:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return ExactGELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")
