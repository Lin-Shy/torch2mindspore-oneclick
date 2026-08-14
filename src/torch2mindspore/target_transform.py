from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .canonical_spec import ModelSpec
from .errors import ErrorCode, fail


def feature_matrix(
    features: np.ndarray | Mapping[str, Any],
    spec: ModelSpec,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    columns = spec.input.feature_columns
    if not isinstance(features, Mapping) and hasattr(features, "columns") and hasattr(features, "__getitem__"):
        features = {str(column): np.asarray(features[column]) for column in features.columns}
    if isinstance(features, Mapping):
        missing = [column for column in columns if column not in features]
        if missing:
            fail(
                ErrorCode.FEATURE_CONTRACT_CONFLICT,
                "Required engineered feature columns are missing",
                role="runtime.features",
                expected=list(columns),
                actual={"missing": missing[:8]},
            )
        arrays = {str(key): np.asarray(value).reshape(-1) for key, value in features.items()}
        lengths = {len(value) for value in arrays.values()}
        if len(lengths) != 1:
            fail(
                ErrorCode.FEATURE_CONTRACT_CONFLICT,
                "Feature columns have different row counts",
                role="runtime.features",
            )
        try:
            matrix = np.column_stack([np.asarray(arrays[column], dtype=np.float64) for column in columns])
        except (TypeError, ValueError) as exc:
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, f"Feature values must be numeric: {exc}", role="runtime.features")
        feature_map = arrays
    else:
        try:
            matrix = np.asarray(features, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, f"Feature matrix must be numeric: {exc}", role="runtime.features")
        if matrix.ndim != 2 or matrix.shape[1] != spec.input.feature_count:
            fail(
                ErrorCode.FEATURE_CONTRACT_CONFLICT,
                "Feature matrix shape does not match the artifact contract",
                role="runtime.features",
                expected=[None, spec.input.feature_count],
                actual=list(matrix.shape),
            )
        feature_map = {column: matrix[:, index] for index, column in enumerate(columns)}
    if not np.isfinite(matrix).all():
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Feature matrix contains NaN or Inf", role="runtime.features")
    return matrix, feature_map


def normalize_features(matrix: np.ndarray, spec: ModelSpec) -> np.ndarray:
    mean = np.asarray(spec.input.feature_mean, dtype=np.float64).reshape(1, -1)
    std = np.asarray(spec.input.feature_std, dtype=np.float64).reshape(1, -1)
    if matrix.ndim != 2 or mean.shape[1] != matrix.shape[1] or std.shape[1] != matrix.shape[1]:
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Normalization shape mismatch", role="runtime.preprocessing")
    safe_std = np.where(std > 1e-12, std, 1.0)
    normalized = (matrix - mean) / safe_std
    if not np.isfinite(normalized).all():
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Normalization produced NaN or Inf", role="runtime.preprocessing")
    return normalized.astype(np.float32)


def clip_transformed(values: np.ndarray, spec: ModelSpec) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=np.float64), spec.output.transformed_min, spec.output.transformed_max)


def inverse_target(
    values: np.ndarray,
    spec: ModelSpec,
    feature_map: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    transformed = np.asarray(values, dtype=np.float64).reshape(-1) * spec.output.target_scale
    mode = spec.output.target_mode
    if mode == "rigid_peak_ratio":
        if feature_map is None or "rigid_kinney_peak_pa" not in feature_map:
            fail(
                ErrorCode.FEATURE_CONTRACT_CONFLICT,
                "rigid_peak_ratio requires rigid_kinney_peak_pa",
                role="runtime.postprocessing",
            )
        baseline = np.maximum(np.asarray(feature_map["rigid_kinney_peak_pa"], dtype=np.float64).reshape(-1), 1.0)
        return np.exp(transformed) * baseline
    if mode == "peak_absolute_log1p":
        return np.expm1(transformed) - 101325.0
    if mode in {"log1p", "residual_ridge", "log_ratio_ridge"}:
        return np.expm1(transformed)
    return transformed


def clip_raw_target(values: np.ndarray, spec: ModelSpec) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if spec.output.target_mode in {"log1p", "residual_ridge", "log_ratio_ridge"}:
        result = np.minimum(result, spec.output.raw_max)
    return result
