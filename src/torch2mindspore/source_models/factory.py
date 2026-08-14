from __future__ import annotations

from torch import nn

from ..canonical_spec import ModelSpec
from ..errors import ErrorCode, fail
from .cnn import CNNRegressor
from .dnn import DNNRegressor
from .rnn import RNNRegressor
from .transformer import TransformerRegressor


def build_source_model(spec: ModelSpec) -> nn.Module:
    builders = {
        "dnn": DNNRegressor,
        "cnn": CNNRegressor,
        "rnn": RNNRegressor,
        "transformer": TransformerRegressor,
    }
    try:
        return builders[spec.identity.model_family](spec)
    except (KeyError, TypeError, ValueError) as exc:
        fail(
            ErrorCode.UNSUPPORTED_MODEL_CONFIG, f"Could not construct PyTorch reference model: {exc}", role="model_spec"
        )
