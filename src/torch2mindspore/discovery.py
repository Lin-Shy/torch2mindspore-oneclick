from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ErrorCode, fail

REFERENCE_KEYS = (
    "reference_file",
    "validation_reference_file",
    "physics_reference_file",
    "physics_validation_reference_file",
    "residual_reference_file",
    "residual_validation_reference_file",
)
FOLD_PATTERN = re.compile(r"^fold-(0[1-5])$")


@dataclass(frozen=True)
class SourceBundle:
    checkpoint: Path
    args: Path
    feature_manifest: Path | None
    calibration: Path
    references: dict[str, Path]
    target_dir: Path
    fold_dir: Path
    fold_index: int | None
    warnings: tuple[str, ...]


def _input_path(value: str | Path, role: str) -> Path:
    text = str(value)
    if "://" in text:
        fail(ErrorCode.REFERENCE_PATH_ESCAPE, "URLs are not accepted", role=role, actual=text)
    return Path(value).expanduser().resolve()


def _required_file(path: Path, code: ErrorCode, role: str, action: str) -> Path:
    if not path.is_file():
        fail(code, "Required file was not found", role=role, expected=str(path), action=action)
    return path


def _load_json_object(path: Path, role: str) -> dict[str, Any]:
    import json

    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, f"Invalid JSON: {exc}", role=role, actual=path.name)
    if not isinstance(payload, dict):
        fail(
            ErrorCode.FEATURE_CONTRACT_CONFLICT, "JSON root must be an object", role=role, actual=type(payload).__name__
        )
    return payload


def resolve_reference(fold_dir: Path, value: Any, *, key: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute() or Path(value).name != value:
        fail(
            ErrorCode.REFERENCE_PATH_ESCAPE,
            "Calibration reference must be a fold-local relative filename",
            role=f"calibration.{key}",
            expected="relative filename without directories",
            actual=value,
        )
    candidate = (fold_dir / value).resolve()
    try:
        candidate.relative_to(fold_dir)
    except ValueError:
        fail(ErrorCode.REFERENCE_PATH_ESCAPE, "Calibration reference escapes fold directory", role=key, actual=value)
    if candidate.parent != fold_dir or candidate.is_symlink():
        fail(
            ErrorCode.REFERENCE_PATH_ESCAPE,
            "Calibration reference is outside the safe fold boundary",
            role=key,
            actual=value,
        )
    return _required_file(
        candidate,
        ErrorCode.REFERENCE_NOT_FOUND,
        f"calibration.{key}",
        "Copy the referenced file into the same fold directory or correct calibration.json.",
    )


def discover(
    checkpoint: str | Path,
) -> SourceBundle:
    checkpoint_path = _input_path(checkpoint, "checkpoint")
    _required_file(
        checkpoint_path,
        ErrorCode.CHECKPOINT_NOT_FOUND,
        "checkpoint",
        "Pass an existing checkpoint_best.pt path.",
    )
    if checkpoint_path.name != "checkpoint_best.pt":
        fail(
            ErrorCode.UNSUPPORTED_CHECKPOINT_KIND,
            "Only checkpoint_best.pt is a complete supported inference checkpoint",
            role="checkpoint",
            expected="checkpoint_best.pt",
            actual=checkpoint_path.name,
        )
    checkpoint_dir = checkpoint_path.parent.resolve()
    match = FOLD_PATTERN.fullmatch(checkpoint_dir.name)
    if match is None:
        fail(
            ErrorCode.UNSUPPORTED_CHECKPOINT_KIND,
            "Automatic discovery requires fold-01 through fold-05",
            role="checkpoint",
            expected="<target_dir>/fold-XX/checkpoint_best.pt",
            actual=str(checkpoint_path),
            action="Restore the checkpoint to its original fold-01 through fold-05 directory.",
        )
    target_dir = checkpoint_dir.parent.resolve()
    args_path = target_dir / "args.json"
    calibration_path = checkpoint_dir / "calibration.json"
    _required_file(
        args_path,
        ErrorCode.ARGS_NOT_FOUND,
        "args",
        f"Restore {target_dir / 'args.json'}.",
    )
    _required_file(
        calibration_path,
        ErrorCode.CALIBRATION_NOT_FOUND,
        "calibration",
        f"Restore {checkpoint_dir / 'calibration.json'}.",
    )
    warnings: list[str] = []
    candidate = target_dir / "feature_manifest.json"
    feature_path = candidate if candidate.is_file() else None
    if feature_path is None:
        warnings.append(f"Optional feature manifest not found at {candidate}")

    calibration_payload = _load_json_object(calibration_path, "calibration")
    reference_dir = calibration_path.parent.resolve()
    references = {
        key: resolve_reference(reference_dir, calibration_payload[key], key=key)
        for key in REFERENCE_KEYS
        if key in calibration_payload
    }
    return SourceBundle(
        checkpoint=checkpoint_path,
        args=args_path,
        feature_manifest=feature_path,
        calibration=calibration_path,
        references=references,
        target_dir=target_dir,
        fold_dir=reference_dir,
        fold_index=int(match.group(1)),
        warnings=tuple(warnings),
    )
