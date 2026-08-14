from __future__ import annotations

import numpy as np
import pytest

from torch2mindspore.calibration import apply_calibration, load_npz_safe, validate_terrain_reference
from torch2mindspore.errors import ConverterError


def test_none_and_feature_bins() -> None:
    values = np.array([10.0, 10.0, 10.0])
    features = {"key": np.array([-1.0, 0.5, 2.0])}
    assert np.array_equal(apply_calibration(values, features, {"type": "none"}), values)
    actual = apply_calibration(
        values,
        features,
        {"type": "feature_bins", "key": "key", "edges": [0.0, 1.0, 2.0], "factors": [2.0, 3.0]},
    )
    assert actual.tolist() == [20.0, 20.0, 30.0]


def test_logratio_ridge() -> None:
    values = np.array([1.0, 3.0])
    features = {"x": np.array([2.0, 4.0])}
    payload = {
        "type": "logratio_ridge",
        "feature_names": ["log_raw_predicted_value", "x"],
        "mean": [0.0, 0.0],
        "std": [1.0, 2.0],
        "coef": [0.0, 0.0, 1.0],
        "factor_min": 0.1,
        "factor_max": 10.0,
    }
    assert np.allclose(apply_calibration(values, features, payload), values * np.exp([1.0, 2.0]))


def _terrain_reference(path, ratio: float) -> None:
    np.savez_compressed(
        path,
        coordinates=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        target_to_physics_ratio=np.array([ratio], dtype=np.float32),
        record_offsets=np.array([0, 1], dtype=np.int64),
        record_names=np.array(["value001_stage01"]),
        value_ids=np.array(["value001"]),
        stage_ids=np.array(["stage01"]),
        yield_kt=np.array([1.0]),
        scaled_blast_height=np.array([10.0]),
    )


def test_terrain_hybrid_blend(tmp_path) -> None:
    _terrain_reference(tmp_path / "physics.npz", 2.0)
    _terrain_reference(tmp_path / "residual.npz", 1.5)
    validate_terrain_reference(tmp_path / "physics.npz")
    features = {
        "case_name": np.array(["value999_stage01"]),
        "yield_kt": np.array([1.0]),
        "blast_height_m": np.array([10.0]),
        "x": np.array([0.0]),
        "y": np.array([0.0]),
        "z": np.array([0.0]),
        "rigid_kinney_peak_pa": np.array([10.0]),
        "inferred_stage": np.array([1.0]),
    }
    payload = {
        "type": "terrain_hybrid_blend",
        "physics_reference_file": "physics.npz",
        "residual_reference_file": "residual.npz",
        "residual_stages": [1],
        "physics_neighbor": {"blend_weight": 0.25, "neighbor_count": 1},
        "residual_neighbor": {"blend_weight": 0.75, "neighbor_count": 1},
    }
    actual = apply_calibration(np.array([4.0]), features, payload, resource_dir=tmp_path)
    expected = np.exp(0.25 * np.log(4.0) + 0.75 * np.log(6.0))
    assert actual[0] == pytest.approx(expected)


def test_npz_object_array_is_rejected(tmp_path) -> None:
    path = tmp_path / "unsafe.npz"
    np.savez(path, bad=np.array([{"unsafe": True}], dtype=object))
    with pytest.raises(ConverterError):
        load_npz_safe(path)
