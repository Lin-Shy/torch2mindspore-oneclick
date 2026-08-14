from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Scene = Literal["city1", "city2", "city3", "terrain1", "terrain2", "rigid_ground"]
Target = Literal["peak", "impulse", "arrival"]
ModelFamily = Literal["dnn", "cnn", "rnn", "transformer"]
LayoutVariant = Literal["standard", "rigid_ground_legacy"]
CalibrationType = Literal["none", "feature_bins", "logratio_ridge", "terrain_hybrid_blend"]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class IdentitySpec(FrozenModel):
    scene: Scene
    target: Target
    model_family: ModelFamily
    suite_name: str = Field(min_length=1)
    fold_index: int = Field(ge=1, le=5)
    dataset_fingerprint: str = Field(min_length=1)


class InputSpec(FrozenModel):
    dtype: Literal["float32"] = "float32"
    feature_count: int = Field(gt=0)
    feature_columns: tuple[str, ...]
    feature_mean: tuple[float, ...]
    feature_std: tuple[float, ...]
    feature_mode: str
    calibration_feature_mode: str


class NetworkSpec(FrozenModel):
    activation: Literal["relu", "gelu", "silu"] = "silu"
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    norm: Literal["batch_norm", "layer_norm", "none"] = "batch_norm"
    batch_norm: bool = True
    hidden_dims: tuple[int, ...] = ()
    cnn_channels: tuple[int, ...] = ()
    cnn_kernel_size: int | None = None
    rnn_hidden_dim: int | None = None
    rnn_layers: int | None = None
    rnn_cell: Literal["gru", "lstm"] | None = None
    rnn_bidirectional: bool | None = None
    transformer_d_model: int | None = None
    transformer_heads: int | None = None
    transformer_layers: int | None = None
    transformer_ff_dim: int | None = None


class OutputSpec(FrozenModel):
    dtype: Literal["float32"] = "float32"
    shape: tuple[None, Literal[1]] = (None, 1)
    target_scale: float
    target_mode: str
    transformed_min: float
    transformed_max: float
    raw_min: float
    raw_max: float


class CalibrationSpec(FrozenModel):
    type: CalibrationType
    source_file: Literal["calibration.json"] = "calibration.json"
    reference_files: tuple[str, ...] = ()


class ModelSpec(FrozenModel):
    schema_version: Literal[1] = 1
    source_contract: Literal["six_scene_pytorch_baseline_v1"] = "six_scene_pytorch_baseline_v1"
    identity: IdentitySpec
    layout_variant: LayoutVariant
    input: InputSpec
    network: NetworkSpec
    output: OutputSpec
    calibration: CalibrationSpec


def parse_int_list(value: object, *, default: tuple[int, ...] = ()) -> tuple[int, ...]:
    parts = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    result = tuple(int(float(str(item).strip())) for item in parts if str(item).strip())
    return result or default
