from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import ErrorCode, fail


def safe_load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment gate
        fail(ErrorCode.UNSAFE_CHECKPOINT, f"PyTorch is not installed: {exc}", role="checkpoint")
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except (RuntimeError, ValueError, OSError):
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=False)
    except Exception as exc:
        fail(
            ErrorCode.UNSAFE_CHECKPOINT,
            f"Checkpoint could not be loaded with weights_only=True: {exc}",
            role="checkpoint",
            actual=path.name,
            action="Re-export a safe tensor-only checkpoint; unsafe pickle loading is never enabled.",
        )
    if not isinstance(payload, dict):
        fail(
            ErrorCode.UNSAFE_CHECKPOINT,
            "Checkpoint root must be a dictionary",
            role="checkpoint",
            expected="dict",
            actual=type(payload).__name__,
        )
    return payload
