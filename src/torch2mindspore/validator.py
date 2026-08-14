from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .canonical_spec import ModelSpec
from .errors import ErrorCode, fail
from .mindspore_models import build_mindspore_model
from .source_models import build_source_model
from .source_schema import SourceData


@dataclass(frozen=True)
class VerificationResult:
    report: dict[str, Any]
    inputs: np.ndarray
    pytorch_outputs: np.ndarray
    mindspore_outputs: np.ndarray


def strict_load_source(source: SourceData):
    model = build_source_model(source.model_spec)
    try:
        model.load_state_dict(source.checkpoint["state_dict"], strict=True)
    except RuntimeError as exc:
        fail(
            ErrorCode.SOURCE_STRICT_LOAD,
            f"PyTorch reference model strict load failed: {exc}",
            role="checkpoint.state_dict",
            action="Check args.json and the source contract version; structure guessing is disabled.",
        )
    model.eval()
    return model


def verification_vectors(feature_count: int) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(20260814)
    result: list[tuple[str, np.ndarray]] = []
    for batch in (1, 7, 32):
        size = batch * feature_count
        patterns = {
            "zeros": np.zeros((batch, feature_count), dtype=np.float32),
            "ones": np.ones((batch, feature_count), dtype=np.float32),
            "negative_ones": -np.ones((batch, feature_count), dtype=np.float32),
            "linspace": np.linspace(-1.0, 1.0, size, dtype=np.float32).reshape(batch, feature_count),
            "standard_normal": rng.standard_normal((batch, feature_count)).astype(np.float32),
            "clipped_large": np.clip(rng.standard_normal((batch, feature_count)) * 8.0, -5.0, 5.0).astype(np.float32),
        }
        result.extend((f"batch_{batch}:{name}", value) for name, value in patterns.items())
    return result


def tolerance_for(spec: ModelSpec) -> tuple[float, float]:
    return (1e-5, 1e-5) if spec.identity.model_family in {"dnn", "cnn"} else (1e-4, 1e-4)


def _pytorch_forward(model: Any, values: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        output = model(torch.from_numpy(values)).detach().cpu().numpy()
    return np.asarray(output, dtype=np.float32)


def _mindspore_forward(model: Any, values: np.ndarray) -> np.ndarray:
    from mindspore import Tensor

    output = model(Tensor(values))
    return np.asarray(output.asnumpy(), dtype=np.float32)


def verify_networks(source_model: Any, mindspore_model: Any, spec: ModelSpec) -> VerificationResult:
    atol, rtol = tolerance_for(spec)
    all_inputs: list[np.ndarray] = []
    all_pt: list[np.ndarray] = []
    all_ms: list[np.ndarray] = []
    cases: list[dict[str, Any]] = []
    max_abs = 0.0
    max_rel = 0.0
    for name, values in verification_vectors(spec.input.feature_count):
        pt_output = _pytorch_forward(source_model, values)
        ms_output = _mindspore_forward(mindspore_model, values)
        if pt_output.shape != (len(values), 1) or ms_output.shape != pt_output.shape:
            fail(
                ErrorCode.NUMERICAL_PARITY,
                "Forward output shape mismatch",
                role=name,
                expected=list(pt_output.shape),
                actual=list(ms_output.shape),
            )
        if not np.isfinite(pt_output).all() or not np.isfinite(ms_output).all():
            fail(ErrorCode.NUMERICAL_PARITY, "Forward output contains NaN or Inf", role=name)
        absolute = np.abs(pt_output.astype(np.float64) - ms_output.astype(np.float64))
        relative = absolute / np.maximum(np.maximum(np.abs(pt_output), np.abs(ms_output)), 1e-12)
        case_abs = float(np.max(absolute, initial=0.0))
        case_rel = float(np.max(relative, initial=0.0))
        passed = bool(np.allclose(pt_output, ms_output, atol=atol, rtol=rtol))
        cases.append(
            {
                "name": name,
                "batch": len(values),
                "max_abs_error": case_abs,
                "max_rel_error": case_rel,
                "status": "pass" if passed else "fail",
            }
        )
        max_abs = max(max_abs, case_abs)
        max_rel = max(max_rel, case_rel)
        all_inputs.append(values)
        all_pt.append(pt_output)
        all_ms.append(ms_output)
        if not passed:
            fail(
                ErrorCode.NUMERICAL_PARITY,
                "PyTorch and MindSpore outputs exceed the fixed family threshold",
                role=name,
                expected={"atol": atol, "rtol": rtol},
                actual={"max_abs_error": case_abs, "max_rel_error": case_rel},
            )
    return VerificationResult(
        report={
            "network_parity": "pass",
            "postprocess_schema_validation": "pass",
            "real_sample_end_to_end_parity": "not_run",
            "seed": 20260814,
            "atol": atol,
            "rtol": rtol,
            "max_abs_error": max_abs,
            "max_rel_error": max_rel,
            "cases": cases,
        },
        inputs=np.concatenate(all_inputs),
        pytorch_outputs=np.concatenate(all_pt),
        mindspore_outputs=np.concatenate(all_ms),
    )


def save_and_strict_reload(model: Any, spec: ModelSpec, checkpoint_path: Path) -> Any:
    import mindspore as ms

    ms.save_checkpoint(model, str(checkpoint_path))
    reloaded = build_mindspore_model(spec)
    try:
        parameters = ms.load_checkpoint(str(checkpoint_path))
        not_in_net, not_in_checkpoint = ms.load_param_into_net(reloaded, parameters, strict_load=True)
    except Exception as exc:
        fail(ErrorCode.MS_STRICT_LOAD, f"MindSpore checkpoint strict reload failed: {exc}", role="model.ckpt")
    if not_in_net or not_in_checkpoint:
        fail(
            ErrorCode.MS_STRICT_LOAD,
            "MindSpore checkpoint strict reload coverage is incomplete",
            role="model.ckpt",
            expected={"not_in_net": [], "not_in_checkpoint": []},
            actual={"not_in_net": list(not_in_net), "not_in_checkpoint": list(not_in_checkpoint)},
        )
    reloaded.set_train(False)
    return reloaded


def verify_saved_vectors(model: Any, inputs: np.ndarray, expected: np.ndarray, *, spec: ModelSpec) -> dict[str, float]:
    actual = _mindspore_forward(model, inputs)
    atol, rtol = tolerance_for(spec)
    absolute = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
    relative = absolute / np.maximum(np.maximum(np.abs(expected), np.abs(actual)), 1e-12)
    max_abs = float(np.max(absolute, initial=0.0))
    max_rel = float(np.max(relative, initial=0.0))
    if not np.allclose(expected, actual, atol=atol, rtol=rtol):
        fail(
            ErrorCode.ARTIFACT_RELOAD,
            "Reloaded MindSpore artifact failed verification vectors",
            role="model.ckpt",
            expected={"atol": atol, "rtol": rtol},
            actual={"max_abs_error": max_abs, "max_rel_error": max_rel},
        )
    return {"max_abs_error": max_abs, "max_rel_error": max_rel}
