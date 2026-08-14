from __future__ import annotations

from mindspore import nn

from ..canonical_spec import ModelSpec
from ..errors import ErrorCode, fail
from .cnn import MSCNNRegressor
from .dnn import MSDNNRegressor
from .rnn import MSReferenceGRURegressor
from .transformer import MSTransformerRegressor


def build_mindspore_model(spec: ModelSpec) -> nn.Cell:
    if spec.identity.model_family == "rnn" and (
        spec.network.rnn_cell != "gru" or spec.network.rnn_layers != 1 or spec.network.rnn_bidirectional
    ):
        fail(
            ErrorCode.UNSUPPORTED_MODEL_CONFIG,
            "Production v1 MindSpore runtime supports single-layer unidirectional GRU only",
            role="model_spec.network",
        )
    builders = {
        "dnn": MSDNNRegressor,
        "cnn": MSCNNRegressor,
        "rnn": MSReferenceGRURegressor,
        "transformer": MSTransformerRegressor,
    }
    try:
        model = builders[spec.identity.model_family](spec)
    except (KeyError, TypeError, ValueError) as exc:
        fail(ErrorCode.UNSUPPORTED_MODEL_CONFIG, f"Could not construct MindSpore model: {exc}", role="model_spec")
    model.set_train(False)
    return model
