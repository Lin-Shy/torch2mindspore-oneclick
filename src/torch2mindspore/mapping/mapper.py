from __future__ import annotations

from typing import Any

import numpy as np
from mindspore import Tensor

from ..canonical_spec import ModelSpec
from ..errors import ErrorCode, fail


class Mapper:
    def __init__(self, state_dict: dict[str, Any], target_model: Any) -> None:
        self.state = state_dict
        self.target_model = target_model
        self.targets = target_model.parameters_dict()
        self.target_by_id = {id(parameter): name for name, parameter in self.targets.items()}
        self.consumed: set[str] = set()
        self.assigned: set[str] = set()
        self.mapped: list[dict[str, Any]] = []
        self.ignored: list[dict[str, str]] = []

    def _array(self, source: str) -> np.ndarray:
        if source not in self.state:
            fail(ErrorCode.PARAMETER_MAPPING, "Expected source tensor is missing", role="state_dict", expected=source)
        value = self.state[source].detach().cpu().numpy()
        if not np.isfinite(value).all():
            fail(ErrorCode.PARAMETER_MAPPING, "Source tensor contains NaN or Inf", role=source)
        return value

    def _target_name(self, parameter: Any) -> str:
        name = self.target_by_id.get(id(parameter))
        if name is None:
            fail(
                ErrorCode.PARAMETER_MAPPING,
                "Target parameter is not registered in the model",
                role="mindspore.parameter",
            )
        return name

    def assign(
        self, source: str, parameter: Any, *, transform: str = "identity", value: np.ndarray | None = None
    ) -> None:
        if source in self.consumed:
            fail(ErrorCode.PARAMETER_MAPPING, "Source tensor would be consumed more than once", role=source)
        target = self._target_name(parameter)
        if target in self.assigned:
            fail(ErrorCode.PARAMETER_MAPPING, "Target parameter would be assigned more than once", role=target)
        array = self._array(source) if value is None else value
        expected = tuple(parameter.shape)
        if tuple(array.shape) != expected:
            fail(
                ErrorCode.PARAMETER_MAPPING,
                "Parameter shape mismatch",
                role=source,
                expected={"target": target, "shape": expected},
                actual=tuple(array.shape),
            )
        parameter.set_data(Tensor(array.astype(np.float32, copy=False), dtype=parameter.dtype))
        self.consumed.add(source)
        self.assigned.add(target)
        self.mapped.append(
            {
                "source": source,
                "target": target,
                "source_shape": list(array.shape),
                "target_shape": list(expected),
                "transform": transform,
                "status": "ok",
            }
        )

    def split_qkv(self, source: str, parameters: tuple[Any, Any, Any]) -> None:
        if source in self.consumed:
            fail(ErrorCode.PARAMETER_MAPPING, "Source tensor would be consumed more than once", role=source)
        array = self._array(source)
        pieces = np.split(array, 3, axis=0)
        target_names: list[str] = []
        for piece, parameter in zip(pieces, parameters, strict=True):
            target = self._target_name(parameter)
            if tuple(piece.shape) != tuple(parameter.shape) or target in self.assigned:
                fail(ErrorCode.PARAMETER_MAPPING, "QKV split target mismatch", role=source, actual=target)
            parameter.set_data(Tensor(piece.astype(np.float32, copy=False), dtype=parameter.dtype))
            self.assigned.add(target)
            target_names.append(target)
        self.consumed.add(source)
        self.mapped.append(
            {
                "source": source,
                "target": target_names,
                "source_shape": list(array.shape),
                "target_shape": [list(piece.shape) for piece in pieces],
                "transform": "split_qkv_axis0",
                "status": "ok",
            }
        )

    def ignore(self, source: str, reason: str) -> None:
        if source not in self.state:
            fail(ErrorCode.PARAMETER_MAPPING, "Expected ignored tensor is missing", role=source)
        self.consumed.add(source)
        self.ignored.append({"source": source, "reason": reason})

    def linear(self, prefix: str, cell: Any) -> None:
        self.assign(f"{prefix}.weight", cell.weight)
        self.assign(f"{prefix}.bias", cell.bias)

    def layer_norm(self, prefix: str, cell: Any) -> None:
        self.assign(f"{prefix}.weight", cell.gamma)
        self.assign(f"{prefix}.bias", cell.beta)

    def batch_norm(self, prefix: str, cell: Any) -> None:
        self.assign(f"{prefix}.weight", cell.gamma)
        self.assign(f"{prefix}.bias", cell.beta)
        self.assign(f"{prefix}.running_mean", cell.moving_mean)
        self.assign(f"{prefix}.running_var", cell.moving_variance)
        self.ignore(f"{prefix}.num_batches_tracked", "PyTorch-only BatchNorm counter")

    def report(self) -> dict[str, Any]:
        unmapped = sorted(set(self.state) - self.consumed)
        uninitialized = sorted(set(self.targets) - self.assigned)
        report = {
            "source_tensor_count": len(self.state),
            "target_parameter_count": len(self.targets),
            "mapped": self.mapped,
            "ignored": self.ignored,
            "unmapped_source": unmapped,
            "uninitialized_target": uninitialized,
        }
        if unmapped or uninitialized:
            fail(
                ErrorCode.PARAMETER_MAPPING,
                "Parameter mapping coverage is incomplete",
                role="parameter_mapping",
                expected={"unmapped_source": [], "uninitialized_target": []},
                actual={"unmapped_source": unmapped, "uninitialized_target": uninitialized},
            )
        return report


def _map_dnn(mapper: Mapper, spec: ModelSpec, model: Any) -> None:
    index = 0
    for block in model.blocks:
        mapper.linear(f"net.{index}", block.dense)
        index += 1
        if block.norm is not None:
            if spec.network.norm == "layer_norm":
                mapper.layer_norm(f"net.{index}", block.norm)
            else:
                mapper.batch_norm(f"net.{index}", block.norm)
            index += 1
        if spec.network.dropout > 0:
            index += 1
        index += 1
    mapper.linear(f"net.{index}", model.output)


def _map_cnn(mapper: Mapper, spec: ModelSpec, model: Any) -> None:
    index = 0
    for block in model.blocks:
        conv_weight = mapper._array(f"encoder.{index}.weight")
        mapper.assign(
            f"encoder.{index}.weight",
            block.conv.weight,
            transform="expand_conv1d_axis2",
            value=np.expand_dims(conv_weight, axis=2),
        )
        mapper.assign(f"encoder.{index}.bias", block.conv.bias)
        mapper.batch_norm(f"encoder.{index + 1}", block.norm)
        index += 3 + (1 if spec.network.dropout > 0 else 0)
    mapper.layer_norm("head.1", model.norm)
    mapper.linear("head.2", model.dense1)
    dense2_index = 5 if spec.layout_variant == "standard" and spec.network.dropout > 0 else 4
    mapper.linear(f"head.{dense2_index}", model.dense2)
    mapper.linear(f"head.{dense2_index + 2}", model.output)


def _map_rnn(mapper: Mapper, model: Any) -> None:
    mapper.linear("input_projection", model.input_projection)
    mapper.assign("rnn.weight_ih_l0", model.w_ih)
    mapper.assign("rnn.weight_hh_l0", model.w_hh)
    mapper.assign("rnn.bias_ih_l0", model.b_ih)
    mapper.assign("rnn.bias_hh_l0", model.b_hh)
    mapper.linear("head.0", model.dense1)
    mapper.linear("head.2", model.output)


def _map_transformer(mapper: Mapper, spec: ModelSpec, model: Any) -> None:
    mapper.assign("position", model.position)
    mapper.linear("input_projection", model.input_projection)
    for index, layer in enumerate(model.layers):
        prefix = f"encoder.layers.{index}"
        mapper.split_qkv(
            f"{prefix}.self_attn.in_proj_weight",
            (layer.q.weight, layer.k.weight, layer.v.weight),
        )
        mapper.split_qkv(
            f"{prefix}.self_attn.in_proj_bias",
            (layer.q.bias, layer.k.bias, layer.v.bias),
        )
        mapper.linear(f"{prefix}.self_attn.out_proj", layer.attention_output)
        mapper.linear(f"{prefix}.linear1", layer.linear1)
        mapper.linear(f"{prefix}.linear2", layer.linear2)
        mapper.layer_norm(f"{prefix}.norm1", layer.norm1)
        mapper.layer_norm(f"{prefix}.norm2", layer.norm2)
    final_norm_prefix = "norm" if spec.layout_variant == "standard" else "head.0"
    dense1_prefix = "head.0" if spec.layout_variant == "standard" else "head.1"
    output_prefix = "head.2" if spec.layout_variant == "standard" else "head.3"
    mapper.layer_norm(final_norm_prefix, model.final_norm)
    mapper.linear(dense1_prefix, model.dense1)
    mapper.linear(output_prefix, model.output)


def map_parameters(state_dict: dict[str, Any], spec: ModelSpec, target_model: Any) -> dict[str, Any]:
    mapper = Mapper(state_dict, target_model)
    family = spec.identity.model_family
    if family == "dnn":
        _map_dnn(mapper, spec, target_model)
    elif family == "cnn":
        _map_cnn(mapper, spec, target_model)
    elif family == "rnn":
        _map_rnn(mapper, target_model)
    elif family == "transformer":
        _map_transformer(mapper, spec, target_model)
    else:  # pragma: no cover - schema guards this
        fail(ErrorCode.UNSUPPORTED_MODEL_CONFIG, "Unknown model family", actual=family)
    return mapper.report()
