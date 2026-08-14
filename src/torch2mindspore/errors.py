from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    CHECKPOINT_NOT_FOUND = "E_CHECKPOINT_NOT_FOUND"
    UNSUPPORTED_CHECKPOINT_KIND = "E_UNSUPPORTED_CHECKPOINT_KIND"
    UNSAFE_CHECKPOINT = "E_UNSAFE_CHECKPOINT"
    ARGS_NOT_FOUND = "E_ARGS_NOT_FOUND"
    CALIBRATION_NOT_FOUND = "E_CALIBRATION_NOT_FOUND"
    REFERENCE_NOT_FOUND = "E_REFERENCE_NOT_FOUND"
    REFERENCE_PATH_ESCAPE = "E_REFERENCE_PATH_ESCAPE"
    SCENE_CONFLICT = "E_SCENE_CONFLICT"
    TARGET_UNKNOWN = "E_TARGET_UNKNOWN"
    MODEL_FAMILY_CONFLICT = "E_MODEL_FAMILY_CONFLICT"
    FINGERPRINT_CONFLICT = "E_FINGERPRINT_CONFLICT"
    FEATURE_CONTRACT_CONFLICT = "E_FEATURE_CONTRACT_CONFLICT"
    UNSUPPORTED_MODEL_CONFIG = "E_UNSUPPORTED_MODEL_CONFIG"
    UNSUPPORTED_CALIBRATION_TYPE = "E_UNSUPPORTED_CALIBRATION_TYPE"
    SOURCE_STRICT_LOAD = "E_SOURCE_STRICT_LOAD"
    PARAMETER_MAPPING = "E_PARAMETER_MAPPING"
    MS_STRICT_LOAD = "E_MS_STRICT_LOAD"
    NUMERICAL_PARITY = "E_NUMERICAL_PARITY"
    ARTIFACT_RELOAD = "E_ARTIFACT_RELOAD"
    IO = "E_IO"


EXIT_CODES: dict[ErrorCode, int] = {
    ErrorCode.CHECKPOINT_NOT_FOUND: 10,
    ErrorCode.ARGS_NOT_FOUND: 10,
    ErrorCode.CALIBRATION_NOT_FOUND: 10,
    ErrorCode.REFERENCE_NOT_FOUND: 10,
    ErrorCode.REFERENCE_PATH_ESCAPE: 10,
    ErrorCode.UNSUPPORTED_CHECKPOINT_KIND: 11,
    ErrorCode.UNSAFE_CHECKPOINT: 11,
    ErrorCode.FEATURE_CONTRACT_CONFLICT: 11,
    ErrorCode.SCENE_CONFLICT: 12,
    ErrorCode.TARGET_UNKNOWN: 12,
    ErrorCode.MODEL_FAMILY_CONFLICT: 12,
    ErrorCode.FINGERPRINT_CONFLICT: 12,
    ErrorCode.UNSUPPORTED_MODEL_CONFIG: 13,
    ErrorCode.UNSUPPORTED_CALIBRATION_TYPE: 13,
    ErrorCode.SOURCE_STRICT_LOAD: 20,
    ErrorCode.PARAMETER_MAPPING: 21,
    ErrorCode.MS_STRICT_LOAD: 21,
    ErrorCode.NUMERICAL_PARITY: 22,
    ErrorCode.ARTIFACT_RELOAD: 23,
    ErrorCode.IO: 30,
}


@dataclass(eq=False)
class ConverterError(Exception):
    code: ErrorCode
    reason: str
    role: str | None = None
    expected: Any = None
    actual: Any = None
    action: str | None = None

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.code]

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code.value,
            "reason": self.reason,
            "file_role": self.role,
            "expected": self.expected,
            "actual": self.actual,
            "next_action": self.action,
        }

    def __str__(self) -> str:
        fields = [f"{self.code.value}: {self.reason}"]
        if self.role:
            fields.append(f"role={self.role}")
        if self.expected is not None:
            fields.append(f"expected={self.expected}")
        if self.actual is not None:
            fields.append(f"actual={self.actual}")
        if self.action:
            fields.append(f"next={self.action}")
        return " | ".join(fields)


def fail(
    code: ErrorCode,
    reason: str,
    *,
    role: str | None = None,
    expected: Any = None,
    actual: Any = None,
    action: str | None = None,
) -> None:
    raise ConverterError(code, reason, role, expected, actual, action)
