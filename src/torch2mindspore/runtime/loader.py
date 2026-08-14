from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mindspore as ms

from ..canonical_spec import ModelSpec
from ..errors import ErrorCode, fail
from ..hashing import sha256_file
from ..mindspore_models import build_mindspore_model


@dataclass(frozen=True)
class ArtifactLoader:
    root: Path
    manifest: dict[str, Any]
    spec: ModelSpec
    calibration: dict[str, Any]
    model: Any

    @classmethod
    def load(cls, root: str | Path) -> ArtifactLoader:
        artifact_root = Path(root).expanduser().resolve()
        try:
            manifest = json.loads((artifact_root / "manifest.json").read_text(encoding="utf-8"))
            spec = ModelSpec.model_validate_json((artifact_root / "model_spec.json").read_text(encoding="utf-8"))
            calibration = json.loads((artifact_root / "calibration" / "calibration.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            fail(ErrorCode.ARTIFACT_RELOAD, f"Artifact metadata is invalid: {exc}", role="artifact")
        if not manifest.get("deployable", False):
            fail(ErrorCode.ARTIFACT_RELOAD, "Artifact is not marked deployable", role="manifest.deployable")
        if manifest.get("identity") != spec.identity.model_dump(mode="json"):
            fail(ErrorCode.ARTIFACT_RELOAD, "Manifest and model spec identity conflict", role="artifact.identity")
        for record in manifest.get("files", []):
            relative = Path(str(record.get("path", "")))
            if relative.is_absolute() or ".." in relative.parts:
                fail(ErrorCode.ARTIFACT_RELOAD, "Manifest file path escapes artifact", role="manifest.files")
            path = (artifact_root / relative).resolve()
            try:
                path.relative_to(artifact_root)
            except ValueError:
                fail(ErrorCode.ARTIFACT_RELOAD, "Manifest file path escapes artifact", role="manifest.files")
            if (
                not path.is_file()
                or sha256_file(path) != record.get("sha256")
                or path.stat().st_size != record.get("bytes")
            ):
                fail(ErrorCode.ARTIFACT_RELOAD, "Artifact file hash or size mismatch", role=relative.as_posix())
        model = build_mindspore_model(spec)
        try:
            parameters = ms.load_checkpoint(str(artifact_root / "model.ckpt"))
            not_in_net, not_in_checkpoint = ms.load_param_into_net(model, parameters, strict_load=True)
        except Exception as exc:
            fail(ErrorCode.ARTIFACT_RELOAD, f"MindSpore model load failed: {exc}", role="model.ckpt")
        if not_in_net or not_in_checkpoint:
            fail(
                ErrorCode.ARTIFACT_RELOAD,
                "MindSpore model strict-load coverage is incomplete",
                role="model.ckpt",
                actual={"not_in_net": list(not_in_net), "not_in_checkpoint": list(not_in_checkpoint)},
            )
        model.set_train(False)
        return cls(artifact_root, manifest, spec, calibration, model)
