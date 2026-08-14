from __future__ import annotations

from torch import nn


def activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU(approximate="none")
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")
