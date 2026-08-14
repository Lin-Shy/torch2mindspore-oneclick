from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from mindspore import Tensor

from ..calibration import apply_calibration
from ..errors import ErrorCode, fail
from ..target_transform import clip_raw_target, clip_transformed, feature_matrix, inverse_target, normalize_features
from .loader import ArtifactLoader


class Predictor:
    def __init__(self, artifact: ArtifactLoader) -> None:
        self.artifact = artifact

    def predict(self, features: np.ndarray | Mapping[str, Any]) -> np.ndarray:
        matrix, feature_map = feature_matrix(features, self.artifact.spec)
        normalized = normalize_features(matrix, self.artifact.spec)
        transformed = self.artifact.model(Tensor(normalized)).asnumpy().reshape(-1)
        transformed = clip_transformed(transformed, self.artifact.spec)
        raw = inverse_target(transformed, self.artifact.spec, feature_map)
        calibrated = apply_calibration(
            raw,
            feature_map,
            self.artifact.calibration,
            resource_dir=self.artifact.root / "calibration",
        )
        result = clip_raw_target(calibrated, self.artifact.spec)
        if not np.isfinite(result).all():
            fail(ErrorCode.FEATURE_CONTRACT_CONFLICT, "Postprocessing produced NaN or Inf", role="runtime.output")
        return result
