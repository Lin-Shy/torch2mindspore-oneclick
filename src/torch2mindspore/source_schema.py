from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .canonical_spec import (
    CalibrationSpec,
    IdentitySpec,
    InputSpec,
    ModelSpec,
    NetworkSpec,
    OutputSpec,
    parse_int_list,
)
from .discovery import SourceBundle
from .errors import ErrorCode, fail
from .hashing import sha256_file
from .pytorch_reader import safe_load_checkpoint

SCENES = {"city1", "city2", "city3", "terrain1", "terrain2", "rigid_ground"}
TARGETS = {"peak", "impulse", "arrival"}
FAMILIES = {"dnn", "cnn", "rnn", "transformer"}
CALIBRATION_TYPES = {"none", "feature_bins", "logratio_ridge", "terrain_hybrid_blend"}
TARGET_MODES = {"direct", "rigid_peak_ratio", "peak_absolute_log1p", "log1p", "residual_ridge", "log_ratio_ridge"}
REQUIRED_CHECKPOINT_FIELDS = {
    "model",
    "state_dict",
    "epoch",
    "fold_index",
    "feature_mean",
    "feature_std",
    "feature_columns",
    "target_scale",
    "target_mode",
    "target_min",
    "target_pred_min",
    "target_pred_max",
    "target_prediction_bounds",
    "target_value_min",
    "target_value_max",
    "target_value_bounds",
    "scene_id",
    "dataset_fingerprint",
}
INFERENCE_ARGS_FIELDS = (
    "scene",
    "city",
    "target_key",
    "model_family",
    "suite_name",
    "dataset_fingerprint",
    "activation",
    "dropout",
    "norm",
    "batch_norm",
    "hidden_dims",
    "cnn_channels",
    "cnn_kernel_size",
    "rnn_hidden_dim",
    "rnn_layers",
    "rnn_cell",
    "rnn_bidirectional",
    "transformer_d_model",
    "transformer_heads",
    "transformer_layers",
    "transformer_ff_dim",
    "feature_mode",
    "calibration_feature_mode",
    "target_mode",
    "target_log_scale",
    "target_min_value",
)


@dataclass(frozen=True)
class SourceData:
    bundle: SourceBundle
    checkpoint: dict[str, Any]
    args: dict[str, Any]
    feature_manifest: dict[str, Any] | None
    calibration: dict[str, Any]
    model_spec: ModelSpec

    def inference_args(self) -> dict[str, Any]:
        return {key: self.args[key] for key in INFERENCE_ARGS_FIELDS if key in self.args}


def load_json_object(path: Path, role: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, f"Invalid JSON: {exc}", role=role, actual=path.name)
    if not isinstance(payload, dict):
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT, "JSON root must be an object", role=role, actual=type(payload).__name__
        )
    return payload


def _finite_float(value: Any, *, role: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Expected a finite number", role=role, actual=value)
    if not math.isfinite(result):
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Expected a finite number", role=role, actual=value)
    return result


def _flat_finite(values: Any, *, role: str) -> tuple[float, ...]:
    try:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, f"Invalid numeric array: {exc}", role=role)
    if array.size == 0 or not np.isfinite(array).all():
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Numeric array must be non-empty and finite", role=role)
    return tuple(float(value) for value in array)


def _equal(expected: Any, actual: Any, code: ErrorCode, role: str) -> None:
    if expected != actual:
        fail(code, "Identity or contract values conflict", role=role, expected=expected, actual=actual)


def _validate_checkpoint(payload: dict[str, Any], bundle: SourceBundle) -> None:
    missing = sorted(REQUIRED_CHECKPOINT_FIELDS - payload.keys())
    if missing:
        fail(
            ErrorCode.UNSUPPORTED_CHECKPOINT_KIND,
            "Best checkpoint is missing required inference metadata",
            role="checkpoint",
            expected=sorted(REQUIRED_CHECKPOINT_FIELDS),
            actual={"missing": missing},
        )
    if not isinstance(payload["state_dict"], dict) or not payload["state_dict"]:
        fail(
            ErrorCode.UNSUPPORTED_CHECKPOINT_KIND,
            "state_dict must be a non-empty dictionary",
            role="checkpoint.state_dict",
        )
    fold_index = int(payload["fold_index"])
    if fold_index not in range(1, 6):
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Checkpoint fold_index must be 1 through 5",
            role="checkpoint.fold_index",
        )
    if bundle.fold_index is not None:
        _equal(bundle.fold_index, fold_index, ErrorCode.FEATURE_CONTRACT_CONFLICT, "checkpoint.fold_index")


def _validate_enhanced_manifests(
    bundle: SourceBundle,
    *,
    scene: str,
    target: str,
    family: str,
    suite_name: str,
    fingerprint: str,
) -> None:
    suite_dir = bundle.target_dir.parent
    suite_manifest_path = suite_dir / "manifest.json"
    if suite_manifest_path.is_file():
        suite_manifest = load_json_object(suite_manifest_path, "suite_manifest")
        _equal(
            suite_name,
            str(suite_manifest.get("suite_name", "")),
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "suite_manifest.suite_name",
        )
        targets = [str(value) for value in suite_manifest.get("targets", [])]
        if target not in targets:
            fail(
                ErrorCode.TARGET_UNKNOWN,
                "Suite manifest does not register the target",
                role="suite_manifest.targets",
                actual=targets,
            )

    registry_path = next(
        (parent / "registry.json" for parent in bundle.checkpoint.parents if (parent / "registry.json").is_file()), None
    )
    if registry_path is None:
        return
    registry = load_json_object(registry_path, "registry")
    matches = [
        entry
        for entry in registry.get("suites", [])
        if isinstance(entry, dict)
        and str(entry.get("scene")) == scene
        and str(entry.get("target")) == target
        and str(entry.get("model_family")) == family
        and str(entry.get("suite_name")) == suite_name
    ]
    if len(matches) != 1:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Global registry does not contain exactly one matching suite",
            role="registry.suites",
            expected=1,
            actual=len(matches),
        )
    entry = matches[0]
    _equal(
        fingerprint, str(entry.get("dataset_fingerprint", "")), ErrorCode.FINGERPRINT_CONFLICT, "registry.fingerprint"
    )
    try:
        checkpoint_relative = bundle.checkpoint.relative_to(suite_dir).as_posix()
    except ValueError:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Checkpoint is outside the registered suite",
            role="registry.checkpoints",
        )
    registered = [str(value).replace("\\", "/") for value in entry.get("checkpoints", [])]
    if checkpoint_relative not in registered:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Checkpoint path is not registered for this suite",
            role="registry.checkpoints",
            expected=registered,
            actual=checkpoint_relative,
        )
    manifest_name = entry.get("manifest_path")
    if not isinstance(manifest_name, str) or not manifest_name:
        return
    integrity_path = (registry_path.parent / manifest_name).resolve()
    try:
        integrity_path.relative_to(registry_path.parent)
    except ValueError:
        fail(
            ErrorCode.REFERENCE_PATH_ESCAPE,
            "Registry manifest path escapes model baseline root",
            role="registry.manifest_path",
        )
    integrity = load_json_object(integrity_path, "integrity_manifest")
    files = [record for record in integrity.get("files", []) if isinstance(record, dict)]
    record = next((item for item in files if str(item.get("path", "")).replace("\\", "/") == checkpoint_relative), None)
    if record is None:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Integrity manifest does not list the checkpoint",
            role="integrity_manifest.files",
        )
    _equal(
        int(record.get("size_bytes", -1)),
        bundle.checkpoint.stat().st_size,
        ErrorCode.FEATURE_CONTRACT_CONFLICT,
        "integrity_manifest.size",
    )
    _equal(
        str(record.get("sha256", "")),
        sha256_file(bundle.checkpoint),
        ErrorCode.FEATURE_CONTRACT_CONFLICT,
        "integrity_manifest.sha256",
    )


def _validate_calibration(payload: dict[str, Any], fingerprint: str, bundle: SourceBundle) -> None:
    calibration_type = str(payload.get("type", ""))
    if calibration_type not in CALIBRATION_TYPES:
        fail(
            ErrorCode.UNSUPPORTED_CALIBRATION_TYPE,
            "Calibration type is not part of the production v1 contract",
            role="calibration.type",
            expected=sorted(CALIBRATION_TYPES),
            actual=calibration_type,
        )
    if "dataset_fingerprint" in payload:
        _equal(
            fingerprint,
            str(payload["dataset_fingerprint"]),
            ErrorCode.FINGERPRINT_CONFLICT,
            "calibration.dataset_fingerprint",
        )
    if calibration_type == "feature_bins":
        edges = _flat_finite(payload.get("edges"), role="calibration.edges")
        factors = _flat_finite(payload.get("factors"), role="calibration.factors")
        if len(edges) != len(factors) + 1 or any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Feature-bin edges/factors are inconsistent", role="calibration")
        if not str(payload.get("key", "")):
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Feature-bin calibration key is missing", role="calibration.key")
    elif calibration_type == "logratio_ridge":
        names = tuple(str(item) for item in payload.get("feature_names", []))
        mean = _flat_finite(payload.get("mean"), role="calibration.mean")
        std = _flat_finite(payload.get("std"), role="calibration.std")
        coef = _flat_finite(payload.get("coef"), role="calibration.coef")
        if len(names) != len(mean) or len(std) != len(mean) or len(coef) != len(mean) + 1:
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Log-ratio ridge vector lengths conflict", role="calibration")
        if any(value < 0 for value in std):
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Calibration std must be non-negative", role="calibration.std")
    elif calibration_type == "terrain_hybrid_blend":
        expected = {
            "physics_reference_file",
            "physics_validation_reference_file",
            "residual_reference_file",
            "residual_validation_reference_file",
        }
        if expected - payload.keys() or expected - bundle.references.keys():
            fail(ErrorCode.REFERENCE_NOT_FOUND, "Terrain calibration reference set is incomplete", role="calibration")
        from .calibration import validate_terrain_reference

        for path in bundle.references.values():
            validate_terrain_reference(path)


def _network_spec(args: dict[str, Any], family: str) -> NetworkSpec:
    activation = str(args.get("activation", "silu")).lower()
    norm = str(args.get("norm", "") or ("batch_norm" if args.get("batch_norm", True) else "none")).lower()
    if activation not in {"relu", "gelu", "silu"} or norm not in {"batch_norm", "layer_norm", "none"}:
        fail(ErrorCode.UNSUPPORTED_MODEL_CONFIG, "Unsupported activation or normalization", role="args.network")
    dropout = _finite_float(args.get("dropout", 0.1), role="args.dropout")
    hidden_dims = parse_int_list(args.get("hidden_dims"), default=(256, 128, 64))
    cnn_channels = parse_int_list(args.get("cnn_channels"), default=(32, 64))
    values = [*hidden_dims, *cnn_channels]
    if not 0 <= dropout < 1 or any(value <= 0 for value in values):
        fail(
            ErrorCode.UNSUPPORTED_MODEL_CONFIG,
            "Network dimensions/dropout are outside supported ranges",
            role="args.network",
        )
    kwargs: dict[str, Any] = {
        "activation": activation,
        "dropout": dropout,
        "norm": norm,
        "batch_norm": bool(args.get("batch_norm", True)),
        "hidden_dims": hidden_dims if family == "dnn" else (),
        "cnn_channels": cnn_channels if family == "cnn" else (),
        "cnn_kernel_size": int(args.get("cnn_kernel_size", 3)) if family == "cnn" else None,
        "rnn_hidden_dim": int(args.get("rnn_hidden_dim", 128)) if family == "rnn" else None,
        "rnn_layers": int(args.get("rnn_layers", 1)) if family == "rnn" else None,
        "rnn_cell": str(args.get("rnn_cell", "gru")).lower() if family == "rnn" else None,
        "rnn_bidirectional": bool(args.get("rnn_bidirectional", False)) if family == "rnn" else None,
        "transformer_d_model": int(args.get("transformer_d_model", 64)) if family == "transformer" else None,
        "transformer_heads": int(args.get("transformer_heads", 4)) if family == "transformer" else None,
        "transformer_layers": int(args.get("transformer_layers", 2)) if family == "transformer" else None,
        "transformer_ff_dim": int(args.get("transformer_ff_dim", 256)) if family == "transformer" else None,
    }
    try:
        spec = NetworkSpec(**kwargs)
    except Exception as exc:
        fail(ErrorCode.UNSUPPORTED_MODEL_CONFIG, f"Invalid network configuration: {exc}", role="args.network")
    if family == "cnn" and (spec.cnn_kernel_size is None or spec.cnn_kernel_size <= 0):
        fail(ErrorCode.UNSUPPORTED_MODEL_CONFIG, "CNN kernel size must be positive", role="args.cnn_kernel_size")
    if family == "rnn" and (
        spec.rnn_cell not in {"gru", "lstm"}
        or spec.rnn_hidden_dim is None
        or spec.rnn_hidden_dim <= 0
        or spec.rnn_layers is None
        or spec.rnn_layers <= 0
    ):
        fail(ErrorCode.UNSUPPORTED_MODEL_CONFIG, "Invalid RNN configuration", role="args.rnn")
    if family == "transformer":
        d_model, heads, layers, ff_dim = (
            spec.transformer_d_model,
            spec.transformer_heads,
            spec.transformer_layers,
            spec.transformer_ff_dim,
        )
        if (
            not all(isinstance(value, int) and value > 0 for value in (d_model, heads, layers, ff_dim))
            or d_model % heads
        ):
            fail(
                ErrorCode.UNSUPPORTED_MODEL_CONFIG,
                "Invalid Transformer dimensions or head divisibility",
                role="args.transformer",
            )
    return spec


def validate_source(bundle: SourceBundle) -> SourceData:
    checkpoint = safe_load_checkpoint(bundle.checkpoint)
    args = load_json_object(bundle.args, "args")
    calibration = load_json_object(bundle.calibration, "calibration")
    feature = load_json_object(bundle.feature_manifest, "feature_manifest") if bundle.feature_manifest else None
    _validate_checkpoint(checkpoint, bundle)

    scene = str(args.get("scene", ""))
    city = args.get("city")
    if city is not None:
        _equal(scene, str(city), ErrorCode.SCENE_CONFLICT, "args.scene/city")
    if scene not in SCENES:
        fail(
            ErrorCode.SCENE_CONFLICT, "Unknown scene identity", role="args.scene", expected=sorted(SCENES), actual=scene
        )
    _equal(scene, str(checkpoint["scene_id"]), ErrorCode.SCENE_CONFLICT, "args/checkpoint.scene")

    target = str(args.get("target_key", ""))
    if target not in TARGETS:
        fail(
            ErrorCode.TARGET_UNKNOWN,
            "Unknown or missing target",
            role="args.target_key",
            expected=sorted(TARGETS),
            actual=target,
        )
    family = str(args.get("model_family", ""))
    if family not in FAMILIES:
        fail(ErrorCode.MODEL_FAMILY_CONFLICT, "Unknown model family", role="args.model_family", actual=family)
    _equal(family, str(checkpoint["model"]), ErrorCode.MODEL_FAMILY_CONFLICT, "args/checkpoint.model_family")
    fingerprint = str(args.get("dataset_fingerprint", ""))
    if not fingerprint:
        fail(ErrorCode.FINGERPRINT_CONFLICT, "Dataset fingerprint must be non-empty", role="args.dataset_fingerprint")
    _equal(
        fingerprint,
        str(checkpoint["dataset_fingerprint"]),
        ErrorCode.FINGERPRINT_CONFLICT,
        "args/checkpoint.fingerprint",
    )
    suite_name = str(args.get("suite_name", ""))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", suite_name):
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "suite_name is missing or unsafe for artifact identity",
            role="args.suite_name",
            actual=suite_name,
        )
    _validate_enhanced_manifests(
        bundle,
        scene=scene,
        target=target,
        family=family,
        suite_name=suite_name,
        fingerprint=fingerprint,
    )

    feature_columns = tuple(str(value) for value in checkpoint["feature_columns"])
    means = _flat_finite(checkpoint["feature_mean"], role="checkpoint.feature_mean")
    stds = _flat_finite(checkpoint["feature_std"], role="checkpoint.feature_std")
    if (
        not feature_columns
        or len(feature_columns) != len(set(feature_columns))
        or len(feature_columns) != len(means)
        or len(means) != len(stds)
    ):
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Feature columns/normalization lengths conflict",
            role="checkpoint.features",
        )
    if any(value < 0 for value in stds):
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Feature std must be non-negative", role="checkpoint.feature_std")
    if feature is not None:
        _equal(scene, str(feature.get("scene", "")), ErrorCode.SCENE_CONFLICT, "feature_manifest.scene")
        _equal(target, str(feature.get("target", "")), ErrorCode.TARGET_UNKNOWN, "feature_manifest.target")
        _equal(
            fingerprint,
            str(feature.get("dataset_fingerprint", "")),
            ErrorCode.FINGERPRINT_CONFLICT,
            "feature_manifest.fingerprint",
        )
        _equal(
            list(feature_columns),
            [str(value) for value in feature.get("feature_columns", [])],
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "feature_manifest.feature_columns",
        )
        _equal(
            len(feature_columns),
            int(feature.get("feature_count", -1)),
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "feature_manifest.feature_count",
        )
        _equal(
            str(args.get("feature_mode", "")),
            str(feature.get("feature_mode", "")),
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "feature_manifest.feature_mode",
        )
        calibration_mode = str(args.get("calibration_feature_mode") or args.get("feature_mode", ""))
        _equal(
            calibration_mode,
            str(feature.get("calibration_feature_mode", "")),
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "feature_manifest.calibration_feature_mode",
        )
        calibration_columns = [str(value) for value in feature.get("calibration_feature_columns", [])]
        _equal(
            len(calibration_columns),
            int(feature.get("calibration_feature_count", -1)),
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "feature_manifest.calibration_feature_count",
        )
    _validate_calibration(calibration, fingerprint, bundle)

    target_scale = _finite_float(checkpoint["target_scale"], role="checkpoint.target_scale")
    transformed_min = _finite_float(checkpoint["target_pred_min"], role="checkpoint.target_pred_min")
    transformed_max = _finite_float(checkpoint["target_pred_max"], role="checkpoint.target_pred_max")
    raw_min = _finite_float(checkpoint["target_value_min"], role="checkpoint.target_value_min")
    raw_max = _finite_float(checkpoint["target_value_max"], role="checkpoint.target_value_max")
    if target_scale <= 0 or transformed_min >= transformed_max or raw_min > raw_max:
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Target scale or bounds are invalid", role="checkpoint.output")
    checkpoint_mode = str(checkpoint["target_mode"])
    if checkpoint_mode not in TARGET_MODES:
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "Unknown target transformation mode",
            role="checkpoint.target_mode",
            expected=sorted(TARGET_MODES),
            actual=checkpoint_mode,
        )
    _equal(
        str(args.get("target_mode", "")),
        checkpoint_mode,
        ErrorCode.FEATURE_CONTRACT_CONFLICT,
        "args/checkpoint.target_mode",
    )
    args_scale = _finite_float(args.get("target_log_scale"), role="args.target_log_scale")
    if not math.isclose(args_scale, target_scale, rel_tol=0.0, abs_tol=1e-12):
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT,
            "args and checkpoint target scales conflict",
            role="args/checkpoint.target_scale",
            expected=target_scale,
            actual=args_scale,
        )
    prediction_bounds = checkpoint.get("target_prediction_bounds")
    value_bounds = checkpoint.get("target_value_bounds")
    if not isinstance(prediction_bounds, dict) or not isinstance(value_bounds, dict):
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Target bounds must be JSON objects", role="checkpoint.output")
    _equal(
        transformed_min,
        _finite_float(prediction_bounds.get("min"), role="target_prediction_bounds.min"),
        ErrorCode.FEATURE_CONTRACT_CONFLICT,
        "target_prediction_bounds.min",
    )
    _equal(
        transformed_max,
        _finite_float(prediction_bounds.get("max"), role="target_prediction_bounds.max"),
        ErrorCode.FEATURE_CONTRACT_CONFLICT,
        "target_prediction_bounds.max",
    )
    _equal(
        raw_min,
        _finite_float(value_bounds.get("min"), role="target_value_bounds.min"),
        ErrorCode.FEATURE_CONTRACT_CONFLICT,
        "target_value_bounds.min",
    )
    _equal(
        raw_max,
        _finite_float(value_bounds.get("max"), role="target_value_bounds.max"),
        ErrorCode.FEATURE_CONTRACT_CONFLICT,
        "target_value_bounds.max",
    )

    model_spec = ModelSpec(
        identity=IdentitySpec(
            scene=scene,
            target=target,
            model_family=family,
            suite_name=suite_name,
            fold_index=int(checkpoint["fold_index"]),
            dataset_fingerprint=fingerprint,
        ),
        layout_variant="rigid_ground_legacy" if scene == "rigid_ground" else "standard",
        input=InputSpec(
            feature_count=len(feature_columns),
            feature_columns=feature_columns,
            feature_mean=means,
            feature_std=stds,
            feature_mode=str(args.get("feature_mode", "")),
            calibration_feature_mode=str(args.get("calibration_feature_mode") or args.get("feature_mode", "")),
        ),
        network=_network_spec(args, family),
        output=OutputSpec(
            target_scale=target_scale,
            target_mode=checkpoint_mode,
            transformed_min=transformed_min,
            transformed_max=transformed_max,
            raw_min=raw_min,
            raw_max=raw_max,
        ),
        calibration=CalibrationSpec(
            type=str(calibration["type"]),
            reference_files=tuple(sorted(path.name for path in bundle.references.values())),
        ),
    )
    return SourceData(bundle, checkpoint, args, feature, calibration, model_spec)
