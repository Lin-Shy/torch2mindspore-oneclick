from __future__ import annotations

import numpy as np
import pytest

from torch2mindspore.canonical_spec import CalibrationSpec, IdentitySpec, InputSpec, ModelSpec, NetworkSpec, OutputSpec
from torch2mindspore.errors import ConverterError
from torch2mindspore.target_transform import feature_matrix, inverse_target, normalize_features


def _spec(mode: str = "direct") -> ModelSpec:
    return ModelSpec(
        identity=IdentitySpec(
            scene="city1",
            target="arrival",
            model_family="dnn",
            suite_name="city1-arrival-dnn-cv",
            fold_index=1,
            dataset_fingerprint="abc",
        ),
        layout_variant="standard",
        input=InputSpec(
            feature_count=2,
            feature_columns=("a", "rigid_kinney_peak_pa"),
            feature_mean=(1.0, 10.0),
            feature_std=(0.0, 2.0),
            feature_mode="fixture",
            calibration_feature_mode="fixture",
        ),
        network=NetworkSpec(hidden_dims=(4,)),
        output=OutputSpec(
            target_scale=2.0,
            target_mode=mode,
            transformed_min=-10.0,
            transformed_max=10.0,
            raw_min=0.0,
            raw_max=100.0,
        ),
        calibration=CalibrationSpec(type="none"),
    )


def test_reorders_and_normalizes_with_zero_std() -> None:
    spec = _spec()
    matrix, _features = feature_matrix({"rigid_kinney_peak_pa": [12.0], "extra": [9], "a": [3.0]}, spec)
    assert matrix.tolist() == [[3.0, 12.0]]
    assert normalize_features(matrix, spec).tolist() == [[2.0, 1.0]]


def test_dataframe_style_input_reorders_columns() -> None:
    class Frame:
        columns = ("extra", "rigid_kinney_peak_pa", "a")

        def __init__(self) -> None:
            self._data = {
                "extra": np.array([99.0, 98.0]),
                "rigid_kinney_peak_pa": np.array([12.0, 14.0]),
                "a": np.array([3.0, 5.0]),
            }

        def __getitem__(self, column: str) -> np.ndarray:
            return self._data[column]

    matrix, features = feature_matrix(Frame(), _spec())
    assert matrix.tolist() == [[3.0, 12.0], [5.0, 14.0]]
    assert features["extra"].tolist() == [99.0, 98.0]


def test_missing_feature_and_nan_fail() -> None:
    spec = _spec()
    with pytest.raises(ConverterError):
        feature_matrix({"a": [1.0]}, spec)
    with pytest.raises(ConverterError):
        feature_matrix(np.array([[1.0, np.nan]]), spec)


@pytest.mark.parametrize(
    ("mode", "value", "expected"),
    [
        ("direct", 1.0, 2.0),
        ("log1p", 1.0, np.expm1(2.0)),
        ("peak_absolute_log1p", 6.0, np.expm1(12.0) - 101325.0),
        ("rigid_peak_ratio", 0.0, 10.0),
    ],
)
def test_inverse_target_modes(mode: str, value: float, expected: float) -> None:
    spec = _spec(mode)
    features = {"rigid_kinney_peak_pa": np.array([10.0])}
    assert inverse_target(np.array([value]), spec, features)[0] == pytest.approx(expected)
