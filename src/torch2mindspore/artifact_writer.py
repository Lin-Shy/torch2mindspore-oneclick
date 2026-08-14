from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .errors import ConverterError, ErrorCode, fail
from .hashing import sha256_file
from .source_schema import SourceData
from .validator import VerificationResult, save_and_strict_reload, verify_saved_vectors


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def artifact_id(source: SourceData, checkpoint_sha256: str) -> str:
    identity = source.model_spec.identity
    return (
        f"{identity.scene}-{identity.target}-{identity.model_family}-{identity.suite_name}-"
        f"fold-{identity.fold_index:02d}-{checkpoint_sha256[:12]}"
    )


def _hash_records(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item.name != "manifest.json"):
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return records


def _remove_tree(path: Path) -> None:
    def make_writable_and_retry(function, value, _error_info) -> None:
        os.chmod(value, stat.S_IWRITE)
        function(value)

    shutil.rmtree(path, onerror=make_writable_and_retry)


def _replace_directory(temp: Path, destination: Path) -> None:
    if not destination.exists():
        os.replace(temp, destination)
        return
    backup = destination.parent / f".backup-{destination.name}-{uuid.uuid4().hex}"
    os.replace(destination, backup)
    try:
        os.replace(temp, destination)
    except Exception:
        os.replace(backup, destination)
        raise
    _remove_tree(backup)


def write_artifact(
    source: SourceData,
    mindspore_model: Any,
    mapping_report: dict[str, Any],
    verification: VerificationResult,
    *,
    output_root: Path,
) -> tuple[Path, dict[str, Any]]:
    import mindspore as ms

    checkpoint_hash = sha256_file(source.bundle.checkpoint)
    identifier = artifact_id(source, checkpoint_hash)
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / identifier
    temp = output_root / f".tmp-{uuid.uuid4().hex}"
    temp.mkdir()
    try:
        _write_json(temp / "model_spec.json", source.model_spec.model_dump(mode="json"))
        _write_json(
            temp / "preprocessing.json",
            {
                "input": "engineered_features",
                "dtype": "float32",
                "feature_columns": list(source.model_spec.input.feature_columns),
                "feature_mean": list(source.model_spec.input.feature_mean),
                "feature_std": list(source.model_spec.input.feature_std),
                "zero_std_threshold": 1e-12,
            },
        )
        _write_json(
            temp / "postprocessing.json",
            {
                "target": source.model_spec.identity.target,
                "target_mode": source.model_spec.output.target_mode,
                "target_scale": source.model_spec.output.target_scale,
                "prediction_bounds": {
                    "min": source.model_spec.output.transformed_min,
                    "max": source.model_spec.output.transformed_max,
                    "space": "transformed_target",
                },
                "target_value_bounds": {
                    "min": source.model_spec.output.raw_min,
                    "max": source.model_spec.output.raw_max,
                    "space": "raw_target",
                },
                "calibration_type": source.model_spec.calibration.type,
                "internal_unit": {"peak": "Pa", "impulse": "Pa.s", "arrival": "s"}[source.model_spec.identity.target],
            },
        )
        _write_json(temp / "source" / "args.inference.json", source.inference_args())
        if source.feature_manifest is not None:
            _write_json(temp / "source" / "feature_manifest.json", source.feature_manifest)
        _write_json(temp / "calibration" / "calibration.json", source.calibration)
        for reference in source.bundle.references.values():
            shutil.copy2(reference, temp / "calibration" / reference.name)
        _write_json(temp / "verification" / "parameter_mapping.json", mapping_report)

        reloaded = save_and_strict_reload(mindspore_model, source.model_spec, temp / "model.ckpt")
        reload_metrics = verify_saved_vectors(
            reloaded,
            verification.inputs,
            verification.mindspore_outputs,
            spec=source.model_spec,
        )
        report = dict(verification.report)
        report["artifact_reload"] = {"status": "pass", **reload_metrics}
        _write_json(temp / "verification" / "report.json", report)

        files = _hash_records(temp)
        validation = {
            "status": "pass",
            "max_abs_error": verification.report["max_abs_error"],
            "max_rel_error": verification.report["max_rel_error"],
            "atol": verification.report["atol"],
            "rtol": verification.report["rtol"],
        }
        manifest = {
            "artifact_schema_version": 1,
            "artifact_id": identifier,
            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "converter": {
                "name": "torch2mindspore-oneclick",
                "version": __version__,
                "python": platform.python_version(),
                "torch": __import__("torch").__version__,
                "mindspore": ms.__version__,
                "device": "CPU",
            },
            "identity": source.model_spec.identity.model_dump(mode="json"),
            "source": {
                "contract": source.model_spec.source_contract,
                "checkpoint_file": source.bundle.checkpoint.name,
                "checkpoint_sha256": checkpoint_hash,
                "args_sha256": sha256_file(source.bundle.args),
                "calibration_sha256": sha256_file(source.bundle.calibration),
                "feature_manifest_sha256": sha256_file(source.bundle.feature_manifest)
                if source.bundle.feature_manifest
                else None,
                "reference_sha256": {key: sha256_file(path) for key, path in source.bundle.references.items()},
            },
            "runtime_contract": {
                "input": "engineered_features",
                "input_dtype": "float32",
                "input_shape": [None, source.model_spec.input.feature_count],
                "network_output": "transformed_target",
                "final_output": "calibrated_raw_target",
            },
            "warnings": list(source.bundle.warnings),
            "files": files,
            "validation": validation,
            "conversion_status": "verified",
            "deployable": True,
        }
        _write_json(temp / "manifest.json", manifest)
        _replace_directory(temp, destination)
        return destination, manifest
    except ConverterError:
        if temp.exists():
            _remove_tree(temp)
        raise
    except Exception as exc:
        if temp.exists():
            _remove_tree(temp)
        fail(ErrorCode.IO, f"Artifact write failed: {exc}", role="output", actual=str(destination))
