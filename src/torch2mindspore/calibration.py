from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .errors import ErrorCode, fail


def load_npz_safe(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as payload:
            result = {name: np.asarray(payload[name]) for name in payload.files}
    except (OSError, ValueError) as exc:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT, f"Unsafe or invalid NPZ resource: {exc}", role="calibration.reference"
        )
    for name, value in result.items():
        if value.dtype.hasobject:
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Object arrays are forbidden in NPZ resources", role=name)
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "NPZ resource contains NaN or Inf", role=name)
    return result


def validate_terrain_reference(path: Path) -> None:
    reference = load_npz_safe(path)
    required = {
        "coordinates",
        "target_to_physics_ratio",
        "record_offsets",
        "record_names",
        "value_ids",
        "stage_ids",
        "yield_kt",
        "scaled_blast_height",
    }
    missing = sorted(required - reference.keys())
    if missing:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Terrain reference NPZ is missing required arrays",
            role="calibration.reference",
            actual={"missing": missing},
        )
    coordinates = np.asarray(reference["coordinates"])
    ratios = np.asarray(reference["target_to_physics_ratio"]).reshape(-1)
    offsets = np.asarray(reference["record_offsets"])
    records = len(np.asarray(reference["value_ids"]).reshape(-1))
    record_arrays = ("record_names", "value_ids", "stage_ids", "yield_kt", "scaled_blast_height")
    valid = (
        coordinates.ndim == 2
        and coordinates.shape[1] == 3
        and len(coordinates) == len(ratios)
        and offsets.ndim == 1
        and np.issubdtype(offsets.dtype, np.integer)
        and len(offsets) == records + 1
        and len(offsets) > 1
        and int(offsets[0]) == 0
        and int(offsets[-1]) == len(coordinates)
        and bool(np.all(np.diff(offsets) >= 0))
        and all(len(np.asarray(reference[name]).reshape(-1)) == records for name in record_arrays)
    )
    if not valid:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Terrain reference NPZ arrays have inconsistent dtype or shape",
            role="calibration.reference",
            actual=path.name,
        )


def _column(features: Mapping[str, np.ndarray], name: str, length: int) -> np.ndarray:
    if name not in features:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Calibration feature is missing",
            role=f"calibration.feature.{name}",
            action="Pass a feature mapping with the model and calibration feature columns.",
        )
    value = np.asarray(features[name])
    if value.reshape(-1).shape[0] != length:
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Calibration feature length mismatch", role=name)
    try:
        result = value.astype(np.float64, copy=False).reshape(-1)
    except (TypeError, ValueError):
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Calibration feature must be numeric", role=name)
    if not np.isfinite(result).all():
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Calibration feature contains NaN or Inf", role=name)
    return result


def _calibration_matrix(payload: dict[str, Any], features: Mapping[str, np.ndarray], values: np.ndarray) -> np.ndarray:
    columns: list[np.ndarray] = []
    for name in (str(item) for item in payload.get("feature_names", [])):
        if name == "log_raw_predicted_value":
            columns.append(np.log1p(np.maximum(values, 0.0)))
        else:
            columns.append(_column(features, name, len(values)))
    if not columns:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT, "Calibration feature_names is empty", role="calibration.feature_names"
        )
    return np.column_stack(columns)


def _case_parts(case_name: str) -> tuple[str, str]:
    value_match = re.match(r"(value\d+)", case_name)
    stage_match = re.search(r"_(stage\d+)$", case_name)
    return (
        value_match.group(1) if value_match else case_name.split("_")[0],
        stage_match.group(1) if stage_match else "stage01",
    )


def _actual_stages(features: Mapping[str, np.ndarray], length: int) -> np.ndarray:
    if "case_name" not in features:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT, "Terrain calibration requires case_name", role="calibration.case_name"
        )
    names = np.asarray(features["case_name"]).astype(str).reshape(-1)
    if len(names) != length:
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "case_name length mismatch", role="calibration.case_name")
    stages: list[float] = []
    for name in names:
        _value, stage = _case_parts(name)
        match = re.search(r"(\d+)$", stage)
        stages.append(float(int(match.group(1))) if match else 1.0)
    return np.asarray(stages, dtype=np.float64)


def terrain_neighbor_predictions(
    features: Mapping[str, np.ndarray],
    baseline: np.ndarray,
    reference: dict[str, np.ndarray],
    *,
    neighbor_count: int,
    condition_height_weight: float,
    condition_distance_power: float,
) -> np.ndarray:
    length = len(baseline)
    required_features = ("case_name", "yield_kt", "blast_height_m", "x", "y", "z")
    for name in required_features:
        if name not in features:
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Terrain calibration metadata is incomplete", role=name)
    case_names = np.asarray(features["case_name"]).astype(str).reshape(-1)
    yield_values = _column(features, "yield_kt", length)
    height_values = _column(features, "blast_height_m", length)
    query_coordinates = np.column_stack([_column(features, name, length) for name in ("x", "y", "z")])
    required_arrays = {
        "coordinates",
        "target_to_physics_ratio",
        "record_offsets",
        "value_ids",
        "stage_ids",
        "yield_kt",
        "scaled_blast_height",
    }
    if required_arrays - reference.keys():
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Terrain NPZ schema is incomplete", role="calibration.reference")
    coordinates = np.asarray(reference["coordinates"], dtype=np.float64)
    ratios = np.asarray(reference["target_to_physics_ratio"], dtype=np.float64)
    offsets = np.asarray(reference["record_offsets"], dtype=np.int64)
    value_ids = np.asarray(reference["value_ids"]).astype(str)
    stage_ids = np.asarray(reference["stage_ids"]).astype(str)
    reference_yields = np.maximum(np.asarray(reference["yield_kt"], dtype=np.float64), 1e-8)
    reference_heights = np.maximum(np.asarray(reference["scaled_blast_height"], dtype=np.float64), 1e-8)
    if (
        len(offsets) != len(value_ids) + 1
        or coordinates.ndim != 2
        or coordinates.shape[1] != 3
        or len(ratios) != len(coordinates)
    ):
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Terrain NPZ shapes are inconsistent", role="calibration.reference")

    predictions = np.full(length, np.nan, dtype=np.float64)
    for case_name in np.unique(case_names):
        positions = np.flatnonzero(case_names == case_name)
        query_yield = max(float(yield_values[positions[0]]), 1e-8)
        query_height = max(float(height_values[positions[0]]), 1e-8) / max(float(np.cbrt(query_yield)), 1e-8)
        _value_id, stage_id = _case_parts(case_name)
        candidates = np.flatnonzero(stage_ids == stage_id)
        if len(candidates) == 0:
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "No terrain reference candidate for case", role=case_name)
        yield_distance = np.log10(reference_yields[candidates] / query_yield)
        height_distance = np.log(reference_heights[candidates] / query_height)
        distance = np.sqrt(yield_distance**2 + max(condition_height_weight, 0.0) * height_distance**2)
        order = np.argsort(distance, kind="stable")[: max(1, int(neighbor_count))]
        selected = candidates[order]
        estimates: list[np.ndarray] = []
        weights: list[float] = []
        for record_index, condition_distance in zip(selected, distance[order], strict=True):
            start, stop = int(offsets[record_index]), int(offsets[record_index + 1])
            points = coordinates[start:stop]
            if len(points) == 0:
                fail(
                    ErrorCode.FEATURE_CONTRACT_CONFLICT,
                    "Terrain reference record is empty",
                    role="calibration.reference",
                )
            delta = points[None, :, :] - query_coordinates[positions, None, :]
            nearest = np.argmin(np.sum(delta * delta, axis=2), axis=1)
            estimate = np.maximum(ratios[start:stop][nearest] * np.maximum(baseline[positions], 1.0), 1e-8)
            estimates.append(np.log(estimate))
            weights.append(1.0 / max(float(condition_distance), 1e-6) ** max(condition_distance_power, 1e-6))
        normalized = np.asarray(weights, dtype=np.float64)
        normalized /= max(float(normalized.sum()), 1e-12)
        predictions[positions] = np.exp(np.sum(np.stack(estimates) * normalized[:, None], axis=0))
    if not np.isfinite(predictions).all():
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Terrain interpolation produced NaN or Inf", role="calibration")
    return predictions


def geometric_blend(
    model: np.ndarray,
    neighbor: np.ndarray,
    blend_weight: float,
    *,
    large_disagreement_threshold: float | None,
    lower_neighbor_weight: float,
    stage_values: np.ndarray,
    stage_blend_weights: Sequence[float] | None,
) -> np.ndarray:
    model = np.maximum(np.asarray(model, dtype=np.float64), 1e-8)
    neighbor = np.maximum(np.asarray(neighbor, dtype=np.float64), 1e-8)
    if model.shape != neighbor.shape:
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Terrain blend shapes differ", role="calibration")
    weight: float | np.ndarray = float(np.clip(blend_weight, 0.0, 1.0))
    if stage_blend_weights is not None and len(stage_blend_weights) >= 3:
        stages = np.rint(stage_values).astype(np.int64)
        stage_weights = np.clip(np.asarray(stage_blend_weights[:3], dtype=np.float64), 0.0, 1.0)
        weight = stage_weights[np.clip(stages, 1, 3) - 1]
    if large_disagreement_threshold is not None:
        adaptive = np.full(model.shape, float(weight)) if np.isscalar(weight) else np.asarray(weight).copy()
        prefer_lower = (np.abs(np.log(model / neighbor)) >= max(float(large_disagreement_threshold), 0.0)) & (
            neighbor < model
        )
        adaptive[prefer_lower] = float(np.clip(lower_neighbor_weight, 0.0, 1.0))
        weight = adaptive
    return np.exp((1.0 - weight) * np.log(model) + weight * np.log(neighbor))


def _terrain_neighbors(
    values: np.ndarray,
    features: Mapping[str, np.ndarray],
    payload: dict[str, Any],
    resource_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    baseline = _column(features, "rigid_kinney_peak_pa", len(values))
    physics_options = dict(payload.get("physics_neighbor", {}))
    residual_options = dict(payload.get("residual_neighbor", {}))
    physics_ref = load_npz_safe(resource_dir / str(payload["physics_reference_file"]))
    residual_ref = load_npz_safe(resource_dir / str(payload["residual_reference_file"]))
    physics = terrain_neighbor_predictions(
        features,
        baseline,
        physics_ref,
        neighbor_count=int(physics_options.get("neighbor_count", 8)),
        condition_height_weight=float(physics_options.get("condition_height_weight", 0.5)),
        condition_distance_power=float(physics_options.get("condition_distance_power", 2.0)),
    )
    residual_factor = terrain_neighbor_predictions(
        features,
        np.ones(len(values), dtype=np.float64),
        residual_ref,
        neighbor_count=int(residual_options.get("neighbor_count", 6)),
        condition_height_weight=float(residual_options.get("condition_height_weight", 1.0)),
        condition_distance_power=float(residual_options.get("condition_distance_power", 2.0)),
    )
    return physics, np.maximum(values, 1e-8) * residual_factor, _actual_stages(features, len(values))


def apply_calibration(
    values: np.ndarray,
    features: Mapping[str, np.ndarray],
    payload: dict[str, Any],
    *,
    resource_dir: Path | None = None,
) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    calibration_type = str(payload.get("type", ""))
    if calibration_type == "none":
        return result
    if calibration_type == "feature_bins":
        keys = _column(features, str(payload.get("key", "")), len(result))
        edges = np.asarray(payload["edges"], dtype=np.float64)
        factors = np.asarray(payload["factors"], dtype=np.float64)
        calibrated = result.copy()
        for index, factor in enumerate(factors):
            left, right = edges[index], edges[index + 1]
            mask = (
                keys < right
                if index == 0
                else keys >= left
                if index == len(edges) - 2
                else (keys >= left) & (keys < right)
            )
            calibrated[mask] *= float(factor)
        return calibrated
    if calibration_type == "logratio_ridge":
        matrix = _calibration_matrix(payload, features, result)
        mean = np.asarray(payload["mean"], dtype=np.float64)
        std = np.where(np.asarray(payload["std"], dtype=np.float64) > 1e-12, payload["std"], 1.0)
        coef = np.asarray(payload["coef"], dtype=np.float64)
        log_factor = coef[0] + ((matrix - mean) / std) @ coef[1:]
        factor_min = max(float(payload.get("factor_min", 0.0)), 1e-8)
        factor_max = max(float(payload.get("factor_max", np.inf)), 1e-8)
        return result * np.exp(np.clip(log_factor, np.log(factor_min), np.log(factor_max)))
    if calibration_type == "terrain_hybrid_blend":
        if resource_dir is None:
            fail(ErrorCode.REFERENCE_NOT_FOUND, "Terrain calibration resources are unavailable", role="calibration")
        physics, residual, actual_stages = _terrain_neighbors(result, features, payload, resource_dir)
        inferred_stages = _column(features, "inferred_stage", len(result))
        physics_options = dict(payload.get("physics_neighbor", {}))
        residual_options = dict(payload.get("residual_neighbor", {}))
        physics_prediction = geometric_blend(
            result,
            physics,
            float(physics_options.get("blend_weight", 0.25)),
            large_disagreement_threshold=physics_options.get("large_disagreement_threshold"),
            lower_neighbor_weight=float(physics_options.get("lower_neighbor_weight", 1.0)),
            stage_values=inferred_stages,
            stage_blend_weights=physics_options.get("stage_blend_weights"),
        )
        residual_prediction = geometric_blend(
            result,
            residual,
            float(residual_options.get("blend_weight", 0.75)),
            large_disagreement_threshold=residual_options.get("large_disagreement_threshold"),
            lower_neighbor_weight=float(residual_options.get("lower_neighbor_weight", 1.0)),
            stage_values=actual_stages,
            stage_blend_weights=residual_options.get("stage_blend_weights"),
        )
        residual_stages = np.asarray(payload.get("residual_stages", [1]), dtype=np.int64)
        return np.where(
            np.isin(np.rint(actual_stages).astype(np.int64), residual_stages), residual_prediction, physics_prediction
        )
    fail(
        ErrorCode.UNSUPPORTED_CALIBRATION_TYPE,
        "Unsupported calibration type",
        expected=["none", "feature_bins", "logratio_ridge", "terrain_hybrid_blend"],
        actual=calibration_type,
    )
